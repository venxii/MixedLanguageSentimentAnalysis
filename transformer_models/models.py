from typing import Dict, List

import torch
from torch import nn
from transformers import AutoModelForSequenceClassification

from peft import LoraConfig, get_peft_model

from .config import TrainingConfig


def create_base_model(cfg: TrainingConfig, id2label: Dict[int, str]) -> nn.Module:
    """Create a standard multilingual transformer classifier (e.g., XLM-R)."""
    num_labels = len(id2label)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id={v: k for k, v in id2label.items()},
    )
    return model


def _parse_lora_targets(target_modules_str: str) -> List[str]:
    return [m.strip() for m in target_modules_str.split(",") if m.strip()]


def create_lora_model(cfg: TrainingConfig, id2label: Dict[int, str]) -> nn.Module:
    """
    Create a LoRA-adapted transformer model.

    Only a small low-rank set of weights are trained; the base model stays frozen or
    mostly frozen, which reduces memory/computation while keeping multilingual knowledge.
    """
    base_model = create_base_model(cfg, id2label)

    target_modules = _parse_lora_targets(cfg.lora_target_modules or "")
    if not target_modules:
        # Reasonable default for many transformer encoders
        target_modules = ["query", "key", "value"]

    peft_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="SEQ_CLS",
        target_modules=target_modules,
    )

    model = get_peft_model(base_model, peft_cfg)
    # For reporting: show how many parameters are trainable vs frozen
    trainable, total = 0, 0
    for p in model.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    print(f"LoRA model created: trainable params {trainable:,} / {total:,} "
          f"({trainable / total * 100:.2f}% of total)")
    return model


