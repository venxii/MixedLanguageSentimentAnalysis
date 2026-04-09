import os
import random
from typing import Dict

import numpy as np
import torch
from datasets import DatasetDict
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from .config import parse_args, TrainingConfig
from .data import load_multilingual_sentiment_dataset, build_tokenizer, tokenize_datasets
from .models import create_base_model, create_lora_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "macro_f1": f1}


def main():
    cfg: TrainingConfig = parse_args()
    set_seed(cfg.seed)

    os.makedirs(cfg.output_dir, exist_ok=True)
    print(f"Using model: {cfg.model_name}")
    print(f"Output dir: {cfg.output_dir}")
    print(f"LoRA enabled: {cfg.use_lora}")

    # 1) Load dataset and tokenizer
    ds, id2label = load_multilingual_sentiment_dataset(cfg)
    tokenizer = build_tokenizer(cfg)
    tokenized: DatasetDict = tokenize_datasets(ds, cfg, tokenizer)

    # 2) Create model (baseline or LoRA)
    if cfg.use_lora:
        model = create_lora_model(cfg, id2label)
    else:
        model = create_base_model(cfg, id2label)

    # 3) TrainingArguments
    # Some older/newer transformers versions have different argument names,
    # so we keep this minimal and call evaluate() explicitly after training.
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_batch_size,
        per_device_eval_batch_size=cfg.per_device_batch_size,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        logging_steps=cfg.logging_steps,
        report_to=[],  # disable wandb by default
    )

    # 4) Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized.get("validation") or tokenized.get("dev") or tokenized["test"],
        compute_metrics=compute_metrics,
    )

    # 5) Train and evaluate
    train_result = trainer.train()
    trainer.save_model(cfg.output_dir)
    metrics = train_result.metrics
    eval_metrics = trainer.evaluate()

    print("Training metrics:", metrics)
    print("Evaluation metrics:", eval_metrics)

    # Save metrics for later comparison with base paper methods
    metrics_path = os.path.join(cfg.output_dir, "metrics.json")
    import json

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": cfg.as_dict(),
                "train_metrics": metrics,
                "eval_metrics": eval_metrics,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()


