"""Optimized SLM Agent to replace Python Code generation with JSON Tool execution."""

import time
import json
from datetime import datetime
from typing import List, Dict, Any

from optimizations.constrained_decoding.constrained_decoder import ConstrainedDecoder
from optimizations.constrained_decoding.context_pruner import ContextPruner
from optimizations.constrained_decoding.prompt_templates import get_system_prompt_for_tool


class OptimizedSLMAgent:
    """
    A drop-in replacement for smolagents.CodeAgent optimized for SLMs.
    Bypasses python code generation and uses CoT JSON extraction directly.
    """
    def __init__(self, tools, model, tool_key=None, name=None, description=None, **kwargs):
        self.tools = tools
        self.model = model
        self.name = name or "OptimizedSLMAgent"
        self.description = description
        
        # We assume one primary tool per agent, which matches the mAIstro original pattern
        self.primary_tool = self.tools[0] if self.tools else None
        
        self.tool_key = tool_key
        # For Master Router, we pass None for tool initially since it maps to multiple tools.
        if self.primary_tool:
            self.decoder = ConstrainedDecoder(tool=self.primary_tool, tool_key=tool_key)
        else:
            self.decoder = None
            
        self.pruner = ContextPruner()

    def run(self, prompt: str) -> str:
        """Process the task using our optimized pipeline."""
        if not self.primary_tool:
            return "Error: OptimizedSLMAgent requires at least one tool."
            
        try:
            # 1. Prune Context
            pruned_prompt, _ = self.pruner.prune_context(
                prompt, 
                domain=self.tool_key or self.primary_tool.name
            )
            
            # 2. Get system prompt for the specific tool
            system_prompt = get_system_prompt_for_tool(self.primary_tool)
            
            # 3. LLM Inference via smolagents.LiteLLMModel
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user", "content": [{"type": "text", "text": pruned_prompt}]}
            ]
            
            # Use LiteLLMModel to get response
            response = self.model(messages)
            llm_output = response.content if hasattr(response, 'content') else str(response)
            
            # 4. Decode parameters
            is_valid = False
            params = {}
            errors = None

            json_data = self._extract_json_from_text(llm_output)
            if json_data and isinstance(json_data, dict) and "parameters" in json_data:
                extracted_params = json_data["parameters"]
                is_valid_json, validation_errors = self.decoder.validator.validate_tool_call(extracted_params)
                if is_valid_json:
                    is_valid = True
                    params = extracted_params
                else:
                    errors = validation_errors
            
            if not is_valid:
                # Regex fallback
                is_valid, params, errors = self.decoder.decode_tool_call(llm_output)
                
            if not is_valid:
                return f"Execution Failed. Validation Errors: {errors}"
                
            # 5. Execute the actual tool function! Let's pass named kwargs to the Tool.
            result = self.primary_tool(**params)
            return str(result)
            
        except Exception as e:
            return f"Agent Error: {str(e)}"
            
    def _extract_json_from_text(self, text: str) -> Any:
        try:
            import re
            json_match = re.search(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(1))
                    
            start_idx = text.find('{')
            end_idx = text.rfind('}')
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                return json.loads(text[start_idx:end_idx+1])
        except Exception:
            pass
        return None
