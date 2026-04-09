## Transformer-Based Multilingual Sentiment Module

This directory contains your **proposed technique** for the project review:

- **Transformer-Based Multilingual Modeling** using pretrained models like `xlm-roberta-base`.
- **LoRA for Efficient Fine-Tuning** using the `peft` library.

The goal is to provide a **modern neural baseline** and a **LoRA-adapted variant**, so you can
compare them against:
- the **base paper / lexicon-based system** in `multilang_sentiment_system.py`, and
- the **dataset-enhanced system** in `dataset_enhanced_system.py`.

### 1. Environment setup

From the project root:

```bash
cd /Users/vedachinta/multilingual_model-main
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Example: train a baseline XLM-R classifier

This uses a small multilingual sentiment dataset from Hugging Face (you can replace it
with your own CSV later).

```bash
source .venv/bin/activate

python -m transformer_models.train_transformer_model \
  --model_name xlm-roberta-base \
  --output_dir runs/xlmr_baseline \
  --use_lora false \
  --num_train_epochs 1 \
  --per_device_batch_size 8
```

### 3. Example: train an XLM-R + LoRA model

```bash
source .venv/bin/activate

python -m transformer_models.train_transformer_model \
  --model_name xlm-roberta-base \
  --output_dir runs/xlmr_lora \
  --use_lora true \
  --lora_r 8 \
  --lora_alpha 16 \
  --num_train_epochs 1 \
  --per_device_batch_size 8
```

### 4. Evaluating and comparing

Both baseline and LoRA runs log:
- accuracy
- macro F1
- loss curves (if you add TensorBoard later)

To **compare with your existing system**, you can:
- run the transformer models on a held-out multilingual test set, and
- run `dataset_enhanced_system.py` on the same set,
- then write a **table** in your report (accuracy/F1 per language, plus qualitative examples).

### 5. Files in this module

- `config.py` – shared configuration / argument parsing.
- `data.py` – dataset loading, preprocessing, label mapping (uses a small public dataset by default).
- `models.py` – baseline transformer classifier and LoRA-wrapped variant.
- `train_transformer_model.py` – end-to-end training + evaluation script with CLI arguments.

