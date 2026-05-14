"""Hardware-aware preset abstraction for memory-sensitive tools."""

from __future__ import annotations

from functools import wraps
from typing import Any, Dict


def detect_hardware_tier() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            if vram_gb < 8:
                return "edge"
            if vram_gb < 16:
                return "mid"
            return "high"
    except Exception:
        pass
    return "edge"


HARDWARE_TIER = detect_hardware_tier()

NNUNET_PRESETS = {
    "standard_3d": {
        "edge": {"configuration": "3d_lowres", "trainer": "nnUNetTrainer", "num_epochs": 200},
        "mid": {"configuration": "3d_fullres", "trainer": "nnUNetTrainer"},
        "high": {"configuration": "3d_fullres", "trainer": "nnUNetTrainerV2"},
    },
    "fast_2d": {
        "edge": {"configuration": "2d", "num_epochs": 100},
        "mid": {"configuration": "2d"},
        "high": {"configuration": "2d"},
    },
}

TOTALSEG_PRESETS = {
    "full_body_ct": {
        "edge": {"task": "total", "fast": True, "device": "cpu"},
        "mid": {"task": "total", "fast": False, "device": "gpu"},
        "high": {"task": "total", "fast": False, "device": "gpu"},
    },
    "organ_specific": {
        "edge": {"fast": True, "device": "cpu"},
        "mid": {"fast": False, "device": "gpu"},
        "high": {"fast": False, "device": "gpu"},
    },
}

PYCARET_PRESETS = {
    "classification_fast": {
        "include": ["lr", "ridge", "dt", "rf", "knn", "nb", "svm"],
        "n_iter": 10,
        "fold": 5,
        "gpu": False,
    },
    "classification_full": {
        "exclude": ["catboost", "lightgbm"],
        "n_iter": 20,
        "fold": 10,
        "gpu": True,
    },
}


def get_preset(tool_name: str, preset_key: str) -> Dict[str, Any]:
    preset_maps = {
        "nnunet_training": NNUNET_PRESETS,
        "nnunet_inference": NNUNET_PRESETS,
        "totalsegmentator": TOTALSEG_PRESETS,
        "pycaret_classification": PYCARET_PRESETS,
        "pycaret_regression": PYCARET_PRESETS,
    }
    presets = preset_maps.get(tool_name, {})
    tier_configs = presets.get(preset_key, {})
    return tier_configs.get(HARDWARE_TIER, tier_configs.get("edge", {}))


def preset_forward_wrapper(tool):
    if getattr(tool, "_preset_wrapped", False):
        return tool
    original_forward = tool.forward
    tool_name = getattr(tool, "name", tool.__class__.__name__)

    @wraps(original_forward)
    def wrapped_forward(*args, preset: str | None = None, **kwargs):
        if preset:
            resolved = get_preset(tool_name, preset)
            merged = dict(resolved)
            merged.update(kwargs)
            kwargs = merged
        return original_forward(*args, **kwargs)

    tool._preset_original_forward = original_forward
    tool.forward = wrapped_forward
    tool._preset_wrapped = True
    if hasattr(tool, "inputs") and "preset" not in tool.inputs:
        tool.inputs = dict(tool.inputs)
        tool.inputs["preset"] = {
            "type": "string",
            "description": "High-level hardware-aware preset label.",
            "required": False,
        }
    return tool


def apply_presets(agent_or_tools: Any):
    tools = getattr(agent_or_tools, "tools", agent_or_tools)
    if isinstance(tools, dict):
        iterable = tools.values()
    elif isinstance(tools, list):
        iterable = tools
    else:
        iterable = []
    for tool in iterable:
        preset_forward_wrapper(tool)
    return agent_or_tools
