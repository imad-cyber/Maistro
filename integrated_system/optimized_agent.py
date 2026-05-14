"""Optimized agents with Week 1 constrained decoding integration."""

from optimizations.constrained_decoding.constrained_decoder import ConstrainedDecoder


class OptimizedRadiomicAgent:
    """Radiomics agent with constrained decoding optimization."""
    
    def __init__(self):
        self.name = "OptimizedRadiomicAgent"
        self.decoder = ConstrainedDecoder("radiomics")
    
    def process(self, prompt: str) -> dict:
        """Process prompt using constrained decoding."""
        is_valid, params, errors = self.decoder.decode_tool_call(prompt)
        
        return {
            "valid": is_valid,
            "parameters": params,
            "errors": errors,
            "agent": self.name
        }


class OptimizedEDAAgent:
    """EDA agent with constrained decoding optimization."""
    
    def __init__(self):
        self.name = "OptimizedEDAAgent"
        self.decoder = ConstrainedDecoder("eda")
    
    def process(self, prompt: str) -> dict:
        """Process prompt using constrained decoding."""
        is_valid, params, errors = self.decoder.decode_tool_call(prompt)
        
        return {
            "valid": is_valid,
            "parameters": params,
            "errors": errors,
            "agent": self.name
        }


class OptimizedClassificationAgent:
    """Classification agent with constrained decoding optimization."""
    
    def __init__(self):
        self.name = "OptimizedClassificationAgent"
        self.decoder = ConstrainedDecoder("classification")
    
    def process(self, prompt: str) -> dict:
        """Process prompt using constrained decoding."""
        is_valid, params, errors = self.decoder.decode_tool_call(prompt)
        
        return {
            "valid": is_valid,
            "parameters": params,
            "errors": errors,
            "agent": self.name
        }


class OptimizedNNUNetAgent:
    """nnUNet agent with constrained decoding optimization."""
    
    def __init__(self):
        self.name = "OptimizedNNUNetAgent"
        self.decoder = ConstrainedDecoder("nnunet")
    
    def process(self, prompt: str) -> dict:
        """Process prompt using constrained decoding."""
        is_valid, params, errors = self.decoder.decode_tool_call(prompt)
        
        return {
            "valid": is_valid,
            "parameters": params,
            "errors": errors,
            "agent": self.name
        }
