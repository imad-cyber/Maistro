"""Baseline configuration for unoptimized agents."""

# LLM Settings (Mock)
LLM_SETTINGS = {
    "model": "mock-baseline",
    "temperature": 0.7,
    "max_tokens": 1000,
}

# Tool configurations
TOOLS = {
    "radiomics": {
        "required_params": ["image_dir", "mask_dir", "output_dir"],
        "optional_params": ["n_workers"],
    },
    "eda": {
        "required_params": ["data_path", "output_dir"],
        "optional_params": ["test_size", "n_workers"],
    },
    "classification": {
        "required_params": ["image_dir", "output_dir"],
        "optional_params": ["model", "batch_size", "n_workers"],
    },
    "nnunet": {
        "required_params": ["image_dir", "model_path", "output_dir"],
        "optional_params": ["n_gpus", "batch_size"],
    },
}

# Test parameters
TEST_BATCH_SIZE = 8
TEST_TIMEOUT = 10  # seconds
