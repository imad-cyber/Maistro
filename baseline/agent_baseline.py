"""Baseline agents without optimizations (mock implementations)."""

class BaselineRadiomicAgent:
    """Mock radiomics extraction agent without optimization."""
    
    def __init__(self):
        self.name = "BaselineRadiomicAgent"
    
    def process(self, prompt: str) -> dict:
        """Process prompt - intentionally naive parameter extraction."""
        # Naive approach: just check if required strings are present
        params = {"tool": "radiomics"}
        
        if "image" in prompt.lower():
            params["image_dir"] = "NOT_EXTRACTED"
        if "mask" in prompt.lower():
            params["mask_dir"] = "NOT_EXTRACTED"
        if "output" in prompt.lower():
            params["output_dir"] = "NOT_EXTRACTED"
        
        return params


class BaselineEDAAgent:
    """Mock EDA agent without optimization."""
    
    def __init__(self):
        self.name = "BaselineEDAAgent"
    
    def process(self, prompt: str) -> dict:
        """Process prompt - intentionally naive parameter extraction."""
        params = {"tool": "eda"}
        
        if "data" in prompt.lower():
            params["data_path"] = "NOT_EXTRACTED"
        if "output" in prompt.lower():
            params["output_dir"] = "NOT_EXTRACTED"
        
        return params


class BaselineClassificationAgent:
    """Mock classification agent without optimization."""
    
    def __init__(self):
        self.name = "BaselineClassificationAgent"
    
    def process(self, prompt: str) -> dict:
        """Process prompt - intentionally naive parameter extraction."""
        params = {"tool": "classification"}
        
        if "image" in prompt.lower():
            params["image_dir"] = "NOT_EXTRACTED"
        if "output" in prompt.lower():
            params["output_dir"] = "NOT_EXTRACTED"
        
        return params


class BaselineNNUNetAgent:
    """Mock nnUNet agent without optimization."""
    
    def __init__(self):
        self.name = "BaselineNNUNetAgent"
    
    def process(self, prompt: str) -> dict:
        """Process prompt - intentionally naive parameter extraction."""
        params = {"tool": "nnunet"}
        
        if "image" in prompt.lower():
            params["image_dir"] = "NOT_EXTRACTED"
        if "model" in prompt.lower():
            params["model_path"] = "NOT_EXTRACTED"
        if "output" in prompt.lower():
            params["output_dir"] = "NOT_EXTRACTED"
        
        return params
