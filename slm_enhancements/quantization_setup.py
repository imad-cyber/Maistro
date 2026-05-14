"""AWQ quantization helpers for edge deployment."""

from __future__ import annotations

from typing import Any, Dict, List


def load_awq_model(model_name_or_path: str, device: str = "cuda"):
    try:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("autoawq is required. Install it from requirements_slm.txt.") from exc

    model = AutoAWQForCausalLM.from_quantized(
        model_name_or_path,
        fuse_layers=True,
        trust_remote_code=True,
        safetensors=True,
        device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    return model, tokenizer


def load_maistro_calibration_dataset() -> List[str]:
    return [
        "Perform comprehensive exploratory data analysis for /path/to/breast_cancer.csv and save to /tmp/eda.",
        "Train a classification model from /path/to/data.csv with target diagnosis and save to /tmp/cls.",
        "Train nnUNet on dataset 135 using a safe 3D preset and save outputs to /tmp/nnunet.",
        "Run TotalSegmentator on /path/to/ct.nii.gz and save masks to /tmp/totalseg.",
        "Extract radiomics from /path/to/images and /path/to/masks into /tmp/radiomics.",
    ]


def quantize_model_awq(model_path: str, output_path: str, quant_config: Dict[str, Any] | None = None):
    try:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("autoawq is required. Install it from requirements_slm.txt.") from exc

    quant_config = quant_config or {
        "zero_point": True,
        "q_group_size": 128,
        "w_bit": 4,
        "version": "GEMM",
    }

    model = AutoAWQForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, use_cache=False)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    calibration_data = load_maistro_calibration_dataset()
    model.quantize(tokenizer, quant_config=quant_config, calib_data=calibration_data)
    model.save_quantized(output_path)
    tokenizer.save_pretrained(output_path)
    return output_path
