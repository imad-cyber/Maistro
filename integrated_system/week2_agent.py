"""Week 2 Agents - Full pipeline with LLM integration, context pruning, and tool execution."""

import time
import json
from typing import Dict, Any, Optional, Tuple
from datetime import datetime

from integrated_system.llm_interface import LLMInterface, LLMFactory
from integrated_system.tool_executor import ToolExecutor
from optimizations.constrained_decoding.constrained_decoder import ConstrainedDecoder
from optimizations.constrained_decoding.context_pruner import ContextPruner
from optimizations.constrained_decoding.prompt_templates import get_system_prompt_for_tool


class Week2AgentBase:
    """
    Base class for Week 2 agents with full pipeline:
    Prompt → Context Pruning → LLM Reasoning → Constrained Decoding → Tool Execution
    """
    
    def __init__(self, tool_name: str, llm: Optional[LLMInterface] = None):
        """
        Initialize Week 2 agent.
        
        Args:
            tool_name: Name of tool (radiomics, eda, classification, nnunet)
            llm: LLMInterface instance. If None, creates local DeepSeek R1
        """
        self.tool_name = tool_name
        self.name = f"Week2{tool_name.capitalize()}Agent"
        
        # Initialize components
        self.llm = llm or self._create_default_llm()
        self.decoder = ConstrainedDecoder(tool_name)
        self.executor = ToolExecutor()
        self.pruner = ContextPruner()
        
        # Metrics
        self.execution_count = 0
        self.total_time = 0.0
        self.execution_history = []
    
    def _create_default_llm(self) -> LLMInterface:
        """Create default LLM (OpenRouter with Mistral 24B)."""
        try:
            # Try to use OpenRouter with API key from environment
            return LLMFactory.create_openrouter_llm(model_name="openrouter/mistralai/mistral-small-3.2-24b-instruct")
        except Exception:
            # Fallback to MockLLM if no API key available
            print("[WARNING] Using mock LLM for testing. Set OPENROUTER_API_KEY to enable real LLM inference.")
            return MockLLM()
    
    def process(self, prompt: str, use_llm: bool = True, aggressive_pruning: bool = False) -> Dict:
        """
        Process user prompt through full Week 2 pipeline.
        
        Args:
            prompt: User prompt
            use_llm: If True, use LLM reasoning. If False, skip to decoding.
            aggressive_pruning: If True, aggressively prune context
            
        Returns:
            Result dict with reasoning, parameters, tool output, and metrics
        """
        start_time = time.time()
        self.execution_count += 1
        
        result = {
            "execution_id": self.execution_count,
            "agent": self.name,
            "timestamp": datetime.now().isoformat(),
            "pipeline": {
                "original_prompt": prompt,
                "pruning": None,
                "llm_reasoning": None,
                "decoding": None,
                "execution": None
            },
            "success": False,
            "errors": []
        }
        
        try:
            # Step 1: Context Pruning
            pruned_prompt, pruning_metrics = self.pruner.prune_context(
                prompt, 
                domain=self.tool_name,
                aggressive=aggressive_pruning
            )
            result["pipeline"]["pruning"] = {
                "original_tokens": pruning_metrics["original_tokens"],
                "pruned_tokens": pruning_metrics["final_tokens"],
                "reduction_percent": pruning_metrics["reduction_percent_tokens"],
                "pruned_prompt": pruned_prompt
            }
            
            # Step 2: LLM Reasoning (optional)
            llm_output = ""
            if use_llm:
                llm_output = self._llm_reasoning(pruned_prompt)
                result["pipeline"]["llm_reasoning"] = {
                    "model": self.llm.model_name if hasattr(self.llm, 'model_name') else "mock",
                    "output": llm_output[:200] + "..." if len(llm_output) > 200 else llm_output,
                    "full_output": llm_output
                }
            else:
                llm_output = pruned_prompt
            
            # Step 3: Constrained Decoding (extract parameters)
            is_valid = False
            params = {}
            errors = None

            # First try JSON extraction route
            json_data = self._extract_json_from_text(llm_output)
            if json_data and isinstance(json_data, dict) and "parameters" in json_data:
                extracted_params = json_data["parameters"]
                # Ensure the tool key is mapped correctly for validation
                extracted_params["tool"] = self.tool_name
                is_valid_json, validation_errors = self.decoder.validator.validate_tool_call(extracted_params)
                if is_valid_json:
                    is_valid = True
                    params = extracted_params
                else:
                    errors = validation_errors
            
            # If JSON extraction failed or was incomplete, fallback to Regex decoder
            if not is_valid:
                is_valid, params, errors = self.decoder.decode_tool_call(llm_output)
                
            result["pipeline"]["decoding"] = {
                "valid": is_valid,
                "extracted_parameters": params,
                "validation_errors": errors if not is_valid else None
            }
            
            if not is_valid:
                result["errors"].append(f"Parameter validation failed: {errors}")
                return result
            
            # Step 4: Tool Execution
            is_executable, exec_errors = self.executor.validate_parameters(self.tool_name, params)
            if not is_executable:
                result["errors"].append(exec_errors)
                return result
            
            execution_result = self.executor.execute(self.tool_name, params)
            result["pipeline"]["execution"] = execution_result
            
            result["success"] = execution_result.get("success", False)
            if not result["success"]:
                result["errors"].append(execution_result.get("error", "Tool execution failed"))
            
        except Exception as e:
            result["errors"].append(f"Pipeline error: {str(e)}")
            return result
        
        # Add timing
        elapsed = time.time() - start_time
        self.total_time += elapsed
        result["metrics"] = {
            "execution_time_seconds": round(elapsed, 3),
            "total_tokens_used": (
                result["pipeline"]["pruning"]["original_tokens"] if result["pipeline"]["pruning"] else 0
            ),
            "pruning_efficiency": (
                result["pipeline"]["pruning"]["reduction_percent"] if result["pipeline"]["pruning"] else 0
            )
        }
        
        self.execution_history.append(result)
        return result
    
    def _extract_json_from_text(self, text: str) -> Optional[Dict]:
        """Extract and parse JSON from LLM output string."""
        import re
        import json
        
        # Try to find JSON in markdown block
        json_match = re.search(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass
                
        # Try to find JSON from first { to last }
        start_idx = text.find('{')
        end_idx = text.rfind('}')
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            try:
                return json.loads(text[start_idx:end_idx+1])
            except json.JSONDecodeError:
                pass
                
        return None
    
    def _llm_reasoning(self, prompt: str) -> str:
        """
        Get LLM reasoning about the prompt.
        
        Args:
            prompt: Pruned prompt
            
        Returns:
            LLM response with structured output
        """
        system_prompt = get_system_prompt_for_tool(self.tool_name)
        
        try:
            response = self.llm.infer(
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=500
            )
            return response
        except Exception as e:
            print(f"[WARNING] LLM inference failed: {str(e)}. Falling back to direct decoding.")
            return prompt
    
    def get_summary(self) -> Dict:
        """Get execution summary for this agent."""
        successful = sum(1 for h in self.execution_history if h["success"])
        
        return {
            "agent": self.name,
            "total_executions": self.execution_count,
            "successful": successful,
            "failed": self.execution_count - successful,
            "success_rate": round(successful / self.execution_count * 100, 2) if self.execution_count > 0 else 0,
            "avg_time_seconds": round(self.total_time / self.execution_count, 3) if self.execution_count > 0 else 0,
            "total_time_seconds": round(self.total_time, 3)
        }


class Week2RadiomicsAgent(Week2AgentBase):
    """Week 2 Radiomics agent - full pipeline."""
    def __init__(self, llm: Optional[LLMInterface] = None):
        super().__init__("radiomics", llm)


class Week2EDAAgent(Week2AgentBase):
    """Week 2 EDA agent - full pipeline."""
    def __init__(self, llm: Optional[LLMInterface] = None):
        super().__init__("eda", llm)


class Week2ClassificationAgent(Week2AgentBase):
    """Week 2 Classification agent - full pipeline."""
    def __init__(self, llm: Optional[LLMInterface] = None):
        super().__init__("classification", llm)


class Week2NNUNetAgent(Week2AgentBase):
    """Week 2 nnUNet agent - full pipeline."""
    def __init__(self, llm: Optional[LLMInterface] = None):
        super().__init__("nnunet", llm)


class Week2RegressionTrainingAgent(Week2AgentBase):
    """Week 2 regression training agent - full pipeline."""
    def __init__(self, llm: Optional[LLMInterface] = None):
        super().__init__("regression_training", llm)


class Week2RegressionInferenceAgent(Week2AgentBase):
    """Week 2 regression inference agent - full pipeline."""
    def __init__(self, llm: Optional[LLMInterface] = None):
        super().__init__("regression_inference", llm)


class MockLLM:
    """Mock LLM for testing without actual LLM backend."""
    
    def __init__(self):
        self.model_name = "mock-llm"
    
    def infer(self, prompt: str, system_prompt: str = None, max_tokens: int = 1000) -> str:
        """Return mock reasoning."""
        return prompt  # Echo back the prompt as mock reasoning
    
    def get_metrics(self) -> Dict:
        """Return mock metrics."""
        return {
            "model": "mock-llm",
            "backend": "mock",
            "total_tokens": 0,
            "total_calls": 0
        }


class AgentRegistry:
    """Registry for all Week 2 agents."""
    
    def __init__(self, llm: Optional[LLMInterface] = None):
        """Initialize agent registry."""
        self.llm = llm
        self.agents = {
            "radiomics": Week2RadiomicsAgent(llm),
            "eda": Week2EDAAgent(llm),
            "classification": Week2ClassificationAgent(llm),
            "nnunet": Week2NNUNetAgent(llm),
            "regression_training": Week2RegressionTrainingAgent(llm),
            "regression_inference": Week2RegressionInferenceAgent(llm)
        }
    
    def process(self, tool_name: str, prompt: str, **kwargs) -> Dict:
        """Process prompt with specified agent."""
        if tool_name not in self.agents:
            raise ValueError(f"Unknown tool: {tool_name}")
        
        return self.agents[tool_name].process(prompt, **kwargs)
    
    def get_all_summaries(self) -> Dict:
        """Get summaries from all agents."""
        return {
            name: agent.get_summary() 
            for name, agent in self.agents.items()
        }
    
    def reset(self):
        """Reset all agents."""
        for agent in self.agents.values():
            agent.execution_count = 0
            agent.total_time = 0.0
            agent.execution_history = []
