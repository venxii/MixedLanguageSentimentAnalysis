import dataclasses
from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainingConfig:
    """Configuration for transformer-based multilingual sentiment experiments."""

    model_name: str = "xlm-roberta-base"
    output_dir: str = "runs/xlmr_baseline"

    # Data
    # Default: use the multilingual sentiment task from tweet_eval (English but emoji-based),
    # you can swap this to your own CSV later.
    dataset_name: str = "tweet_eval"
    dataset_config: str = "emotion"
    text_column: str = "text"
    label_column: str = "label"
    max_length: int = 128

    # Training
    num_train_epochs: int = 1
    per_device_batch_size: int = 8
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    logging_steps: int = 50
    eval_steps: int = 200
    save_steps: int = 200

    # LoRA
    use_lora: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_target_modules: Optional[str] = "query,key,value"

    seed: int = 42

    def as_dict(self):
        return dataclasses.asdict(self)


def parse_args() -> TrainingConfig:
    """Parse CLI arguments into a TrainingConfig."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Transformer-based multilingual sentiment training (with optional LoRA)."
    )

    parser.add_argument("--model_name", type=str, default="xlm-roberta-base")
    parser.add_argument("--output_dir", type=str, default="runs/xlmr_baseline")

    parser.add_argument("--dataset_name", type=str, default="tweet_eval")
    parser.add_argument("--dataset_config", type=str, default="emotion")
    parser.add_argument("--text_column", type=str, default="text")
    parser.add_argument("--label_column", type=str, default="label")
    parser.add_argument("--max_length", type=int, default=128)

    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--per_device_batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--save_steps", type=int, default=200)

    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="query,key,value",
        help="Comma-separated list of attention submodules to adapt.",
    )

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    cfg = TrainingConfig(
        model_name=args.model_name,
        output_dir=args.output_dir,
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        text_column=args.text_column,
        label_column=args.label_column,
        max_length=args.max_length,
        num_train_epochs=args.num_train_epochs,
        per_device_batch_size=args.per_device_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,
        seed=args.seed,
    )
    return cfg


