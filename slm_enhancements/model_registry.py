"""Evidence-guided SLM candidate registry for mAIstro."""

from __future__ import annotations

from .preset_manager import HARDWARE_TIER


MODEL_REGISTRY = {
    "deepseek-r1-14b": {
        "hf_name": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        "awq_name": "casperhansen/deepseek-r1-distill-qwen-14b-awq",
        "backend": "hf",
        "baseline_success": 0.55,
        "vram_fp16_gb": 28,
        "vram_awq_gb": 8,
        "is_reasoning_tuned": True,
        "priority": 1,
    },
    "qwq-32b": {
        "hf_name": "Qwen/QwQ-32B-Preview",
        "backend": "hf",
        "baseline_success": 0.90,
        "vram_fp16_gb": 65,
        "vram_awq_gb": 18,
        "is_reasoning_tuned": True,
        "priority": 2,
    },
    "xlam-2-8b": {
        "hf_name": "Salesforce/xLAM-2-8b-fc-r",
        "backend": "hf",
        "baseline_success": None,
        "vram_fp16_gb": 16,
        "vram_awq_gb": 4.5,
        "is_reasoning_tuned": False,
        "priority": 3,
    },
    "llama-3.1-8b": {
        "hf_name": "meta-llama/Llama-3.1-8B-Instruct",
        "awq_name": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
        "backend": "hf",
        "baseline_success": 0.18,
        "vram_fp16_gb": 16,
        "vram_awq_gb": 4.5,
        "is_reasoning_tuned": False,
        "priority": 4,
    },
    "mistral-7b": {
        "hf_name": "mistralai/Mistral-7B-Instruct-v0.3",
        "awq_name": "TheBloke/Mistral-7B-Instruct-v0.3-AWQ",
        "backend": "hf",
        "baseline_success": 0.10,
        "vram_fp16_gb": 14,
        "vram_awq_gb": 4.0,
        "is_reasoning_tuned": False,
        "priority": 5,
    },
}


def select_model_for_hardware() -> str:
    if HARDWARE_TIER == "high":
        return "qwq-32b"
    if HARDWARE_TIER == "mid":
        return "deepseek-r1-14b"
    return "xlam-2-8b"
