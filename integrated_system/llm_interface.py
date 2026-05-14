"""LLM Interface - Abstraction for local and cloud LLM backends."""

import json
import re
import time
import os
from typing import Dict, Tuple, Optional, Any


class LLMInterface:
    """
    Abstract interface for LLM backends.
    Supports both local models (via ollama) and cloud APIs (via litellm).
    """
    
    def __init__(self, model_type: str = "openrouter", model_name: str = "openrouter/claude-3.5-sonnet", api_key: Optional[str] = None):
        """
        Initialize LLM interface.
        
        Args:
            model_type: "local", "cloud", or "openrouter" (default)
            model_name: Model identifier
                - Local: "deepseek-r1:14b", "llama2:70b", etc. (ollama models)
                - Cloud: "claude-3-sonnet", "gpt-4-turbo", etc.
                - OpenRouter: "openrouter/claude-3.5-sonnet", "openrouter/openai/gpt-4", etc.
            api_key: API key (OpenRouter or other cloud providers). If None, checks OPENROUTER_API_KEY env var.
        """
        self.model_type = model_type
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        self.token_count = 0
        self.total_latency = 0.0
        self.call_count = 0
        
        if model_type == "local":
            self._init_local_model()
        elif model_type == "cloud":
            self._init_cloud_model()
        elif model_type == "openrouter":
            self._init_openrouter_model()
        else:
            raise ValueError(f"Unknown model_type: {model_type}")
    
    def _init_local_model(self):
        """Initialize local model via ollama."""
        try:
            import ollama
            self.client = ollama
            self.backend = "ollama"
            print(f"✓ Ollama client initialized for {self.model_name}")
        except ImportError:
            raise ImportError(
                "ollama package not found. Install with: pip install ollama\n"
                "Or install ollama from https://ollama.ai"
            )
    
    def _init_cloud_model(self):
        """Initialize cloud model via litellm."""
        try:
            import litellm
            self.client = litellm
            self.backend = "litellm"
            print(f"✓ LiteLLM initialized for {self.model_name}")
        except ImportError:
            raise ImportError(
                "litellm package not found. Install with: pip install litellm"
            )
    
    def _init_openrouter_model(self):
        """Initialize OpenRouter model via litellm."""
        if not self.api_key:
            raise ValueError(
                "OpenRouter API key not found. Set OPENROUTER_API_KEY environment variable or pass api_key parameter."
            )
        
        try:
            import litellm
            self.client = litellm
            self.backend = "openrouter"
            # Set OpenRouter API key for litellm
            os.environ["OPENROUTER_API_KEY"] = self.api_key
            print(f"✓ OpenRouter initialized for {self.model_name}")
        except ImportError:
            raise ImportError(
                "litellm package not found. Install with: pip install litellm"
            )
    
    def infer(self, prompt: str, system_prompt: Optional[str] = None, max_tokens: int = 1000) -> str:
        """
        Get LLM inference.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system context
            max_tokens: Maximum tokens in response
            
        Returns:
            LLM response text
            
        Raises:
            RuntimeError: If LLM inference fails
        """
        start_time = time.time()
        
        try:
            if self.backend == "ollama":
                response = self._infer_ollama(prompt, system_prompt, max_tokens)
            elif self.backend == "openrouter":
                response = self._infer_openrouter(prompt, system_prompt, max_tokens)
            else:  # litellm or other
                response = self._infer_litellm(prompt, system_prompt, max_tokens)
            
            latency = time.time() - start_time
            
            # Update metrics
            self.total_latency += latency
            self.call_count += 1
            self._estimate_tokens(prompt, response)
            
            return response
            
        except Exception as e:
            raise RuntimeError(f"LLM inference failed: {str(e)}")
    
    def _infer_ollama(self, prompt: str, system_prompt: Optional[str], max_tokens: int) -> str:
        """Call local ollama model."""
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        
        response = self.client.generate(
            model=self.model_name,
            prompt=full_prompt,
            stream=False,
            options={"num_predict": max_tokens}
        )
        
        return response.get("response", "").strip()
    
    def _infer_litellm(self, prompt: str, system_prompt: Optional[str], max_tokens: int) -> str:
        """Call cloud LLM via litellm."""
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.completion(
            model=self.model_name,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.3
        )
        
        return response.choices[0].message.content.strip()
    
    def _infer_openrouter(self, prompt: str, system_prompt: Optional[str], max_tokens: int) -> str:
        """Call OpenRouter LLM via litellm."""
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        try:
            response = self.client.completion(
                model=self.model_name,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.3,
                api_key=self.api_key
            )
            
            return response.choices[0].message.content.strip()
        except Exception as e:
            raise RuntimeError(f"OpenRouter API call failed: {str(e)}")
    
    def _estimate_tokens(self, prompt: str, response: str):
        """Rough token estimation (4 chars ≈ 1 token)."""
        estimated_tokens = (len(prompt) + len(response)) // 4
        self.token_count += estimated_tokens
    
    def build_prompt(self, task: str, context: Dict[str, Any], example: Optional[Dict] = None) -> str:
        """
        Build structured prompt for agent tasks.
        
        Args:
            task: Task description
            context: Additional context dict
            example: Optional example of expected output
            
        Returns:
            Formatted prompt string
        """
        prompt = f"""You are a medical AI agent. {task}

Context:
- Domain: {context.get('domain', 'unknown')}
- Tool: {context.get('tool', 'unknown')}

Your task: Extract the following parameters from the user's request:
{self._build_param_list(context.get('required_params', []))}

Respond in JSON format:
{{"parameters": {{"key": "value"}}, "reasoning": "your reasoning here"}}"""
        
        if example:
            prompt += f"\n\nExample:\nInput: {example.get('input', '')}\nOutput: {example.get('output', '')}"
        
        return prompt
    
    def _build_param_list(self, params: list) -> str:
        """Build parameter list string."""
        return "\n".join([f"- {p}" for p in params])
    
    def parse_response(self, response: str) -> Tuple[bool, Dict, Optional[str]]:
        """
        Parse LLM response to extract structured data.
        
        Args:
            response: LLM response text
            
        Returns:
            (success, parsed_dict, error_message) tuple
        """
        try:
            # Try to extract JSON from response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if not json_match:
                return False, {}, "No JSON found in response"
            
            json_str = json_match.group(0)
            parsed = json.loads(json_str)
            
            return True, parsed, None
            
        except json.JSONDecodeError as e:
            return False, {}, f"JSON parse error: {str(e)}"
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get performance metrics."""
        avg_latency = self.total_latency / self.call_count if self.call_count > 0 else 0
        
        return {
            "model": self.model_name,
            "backend": self.backend,
            "total_tokens": self.token_count,
            "total_calls": self.call_count,
            "total_latency_ms": self.total_latency * 1000,
            "avg_latency_ms": avg_latency * 1000,
            "avg_tokens_per_call": self.token_count / self.call_count if self.call_count > 0 else 0
        }
    
    def reset_metrics(self):
        """Reset performance metrics."""
        self.token_count = 0
        self.total_latency = 0.0
        self.call_count = 0
    
    def test_connection(self) -> bool:
        """Test LLM connectivity."""
        try:
            print(f"Testing {self.backend} connection...")
            response = self.infer("Respond with 'OK'")
            print(f"✓ Connection successful: {response[:50]}")
            return True
        except Exception as e:
            print(f"✗ Connection failed: {str(e)}")
            return False


class LLMFactory:
    """Factory for creating LLM instances."""
    
    @staticmethod
    def create_local_llm(model_name: str = "deepseek-r1:14b") -> LLMInterface:
        """Create local LLM instance."""
        return LLMInterface(model_type="local", model_name=model_name)
    
    @staticmethod
    def create_cloud_llm(model_name: str = "claude-3-sonnet") -> LLMInterface:
        """Create cloud LLM instance."""
        return LLMInterface(model_type="cloud", model_name=model_name)
    
    @staticmethod
    def create_openrouter_llm(model_name: str = "openrouter/claude-3.5-sonnet", api_key: Optional[str] = None) -> LLMInterface:
        """
        Create OpenRouter LLM instance.
        
        Args:
            model_name: OpenRouter model identifier (e.g., "openrouter/claude-3.5-sonnet")
            api_key: OpenRouter API key. If None, uses OPENROUTER_API_KEY env var
            
        Returns:
            LLMInterface instance or MockLLM if API key unavailable
        """
        try:
            return LLMInterface(model_type="openrouter", model_name=model_name, api_key=api_key)
        except (ValueError, ImportError) as e:
            print(f"[WARNING] OpenRouter initialization failed: {str(e)}")
            print("[WARNING] Falling back to MockLLM. Set OPENROUTER_API_KEY to use real LLM.")
            from integrated_system.week2_agent import MockLLM
            return MockLLM()
