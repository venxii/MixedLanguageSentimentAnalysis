from typing import Dict, Tuple

from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer

from .config import TrainingConfig


def load_multilingual_sentiment_dataset(cfg: TrainingConfig) -> Tuple[DatasetDict, Dict[int, str]]:
    """
    Load a small multilingual sentiment dataset.

    By default this uses the public 'tweet_sentiment_multilingual' dataset from Hugging Face.
    You can replace this with your own CSV (see README for details).
    """
    ds = load_dataset(cfg.dataset_name, cfg.dataset_config)

    # Ensure label mapping is available
    label_names = ds["train"].features[cfg.label_column].names
    id2label = {i: name for i, name in enumerate(label_names)}
    return ds, id2label


def build_tokenizer(cfg: TrainingConfig):
    """Load Hugging Face tokenizer for the chosen transformer model."""
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    return tokenizer


def tokenize_datasets(ds: DatasetDict, cfg: TrainingConfig, tokenizer) -> DatasetDict:
    """Tokenize all splits with truncation/padding."""

    def _tokenize(batch):
        return tokenizer(
            batch[cfg.text_column],
            truncation=True,
            padding="max_length",
            max_length=cfg.max_length,
        )

    tokenized = ds.map(_tokenize, batched=True)
    tokenized = tokenized.rename_column(cfg.label_column, "labels")
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return tokenized


