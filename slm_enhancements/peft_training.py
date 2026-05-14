"""QLoRA/LoRA fine-tuning helpers for mAIstro-specific tool patterns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class LoRAConfig:
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    max_seq_length: int = 2048
    train_data_path: str = "slm_enhancements/training_data/maistro_tool_calls.jsonl"
    output_dir: str = "slm_enhancements/lora_adapters"


def prepare_training_data(raw_examples: List[Dict[str, str]]) -> List[Dict[str, str]]:
    formatted = []
    for example in raw_examples:
        formatted.append(
            {
                "text": (
                    f"<|system|>\n{example['system_prompt']}\n"
                    f"<|user|>\n{example['task']}\n"
                    f"<|assistant|>\nThought: {example['thought']}\n"
                    f"Code:\n```json\n{example['tool_call']}\n```"
                )
            }
        )
    return formatted


def train_lora(base_model_path: str, config: LoRAConfig):
    try:
        from awq import AutoAWQForCausalLM
        from datasets import load_dataset
        from peft import LoraConfig as PeftLoraConfig, TaskType, get_peft_model
        from transformers import AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise ImportError("PEFT training dependencies are missing. Install requirements_slm.txt.") from exc

    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoAWQForCausalLM.from_quantized(base_model_path, device_map="auto", fuse_layers=False)
    peft_config = PeftLoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=config.target_modules,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, peft_config)
    dataset = load_dataset("json", data_files=config.train_data_path)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        args=SFTConfig(
            output_dir=config.output_dir,
            num_train_epochs=config.num_train_epochs,
            per_device_train_batch_size=config.per_device_train_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            learning_rate=config.learning_rate,
            logging_steps=10,
            save_steps=100,
            eval_strategy="no",
            max_seq_length=config.max_seq_length,
        ),
        dataset_text_field="text",
    )
    trainer.train()
    model.save_pretrained(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    return config.output_dir
