"""
B.1 — POS Tagger (teacher-student distillation).

LLM teacher generates silver POS labels, then trains XLM-R student model
with active learning for uncertain tokens.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.core.agent_base import create_llm, invoke_llm_with_retry
from src.core.logger import get_logger
from src.core.storage import load_parquet, save_parquet

log = get_logger(__name__)

# BIS POS tagset for Hindi
BIS_TAGSET = [
    "NN", "NST", "NNP", "PRP", "DEM", "VM", "VAUX", "JJ", "RB",
    "PSP", "RP", "CC", "INJ", "QF", "QC", "QO", "RDP", "NEG",
    "SYM", "PUNCT", "UNK",
]


# ─── LLM Teacher ────────────────────────────────────────────────

def llm_tag_sentence(
    sentence: str,
    llm=None,
) -> List[Dict[str, Any]]:
    """Use LLM to POS-tag a Hindi sentence.

    Returns:
        List of {word, pos, confidence} dicts
    """
    if llm is None:
        llm = create_llm()

    prompt = (
        "Tag each word in this Hindi sentence with its Part-of-Speech.\n"
        f"Tagset: {', '.join(BIS_TAGSET)}\n"
        'Return JSON: {{"tokens": [{{"word": "...", "pos": "...", "confidence": 0.0-1.0}}]}}\n'
        f"Sentence: {sentence}\n"
        "Return ONLY valid JSON."
    )

    try:
        response = invoke_llm_with_retry(llm, prompt)
        json_str = response.strip()
        if json_str.startswith("```"):
            json_str = json_str.split("```")[1]
            if json_str.startswith("json"):
                json_str = json_str[4:]
        result = json.loads(json_str)
        return result.get("tokens", [])
    except Exception as e:
        log.warning(f"POS tagging failed: {e}")
        words = sentence.split()
        return [{"word": w, "pos": "UNK", "confidence": 0.0} for w in words]


def generate_silver_labels(
    corpus_path: str | Path,
    output_path: str | Path,
    sample_size: int = 5000,
    sentence_column: str = "sentence",
) -> pd.DataFrame:
    """Generate silver POS labels for corpus using LLM teacher.

    Args:
        corpus_path: Path to corpus Parquet
        output_path: Output path for labeled data
        sample_size: Number of sentences to label

    Returns:
        DataFrame with POS-labeled sentences
    """
    df = load_parquet(corpus_path)
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)

    llm = create_llm()
    records = []

    for idx, row in df.iterrows():
        sentence = row[sentence_column]
        tokens = llm_tag_sentence(sentence, llm)

        records.append({
            "sentence": sentence,
            "tokens": json.dumps(tokens, ensure_ascii=False),
            "words": [t["word"] for t in tokens],
            "tags": [t["pos"] for t in tokens],
            "confidences": [t.get("confidence", 0.5) for t in tokens],
        })

        if len(records) % 100 == 0:
            log.info(f"  Labeled {len(records):,}/{sample_size}")

    result = pd.DataFrame(records)
    save_parquet(result, output_path)
    log.info(f"[green]✓[/green] Silver POS labels: {len(result):,} sentences → {output_path}")
    return result


# ─── Student Model Training ─────────────────────────────────────

def train_pos_model(
    labeled_path: str | Path,
    output_dir: str | Path,
    base_model: str = "xlm-roberta-base",
    epochs: int = 5,
    learning_rate: float = 2e-5,
    batch_size: int = 16,
    device: str = "cpu",
) -> Path:
    """Train a transformer-based POS tagger on silver labels.

    Args:
        labeled_path: Path to silver-labeled Parquet
        output_dir: Directory for model checkpoints
        base_model: Pre-trained model name
        epochs: Training epochs
        learning_rate: Learning rate
        batch_size: Training batch size
        device: Training device

    Returns:
        Path to saved model
    """
    import torch
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    df = load_parquet(labeled_path)
    tag2id = {tag: i for i, tag in enumerate(BIS_TAGSET)}
    id2tag = {i: tag for tag, i in tag2id.items()}

    # Prepare tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForTokenClassification.from_pretrained(
        base_model, num_labels=len(BIS_TAGSET),
        id2label=id2tag, label2id=tag2id,
    )

    # Tokenize and align labels
    from torch.utils.data import Dataset

    class POSDataset(Dataset):
        def __init__(self, dataframe, tokenizer, tag2id, max_length=128):
            self.data = dataframe
            self.tokenizer = tokenizer
            self.tag2id = tag2id
            self.max_length = max_length

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            row = self.data.iloc[idx]
            words = row["words"] if isinstance(row["words"], list) else json.loads(row["words"])
            tags = row["tags"] if isinstance(row["tags"], list) else json.loads(row["tags"])

            encoding = self.tokenizer(
                words, is_split_into_words=True,
                truncation=True, max_length=self.max_length,
                padding="max_length",
            )

            labels = []
            word_ids = encoding.word_ids()
            prev_word_id = None
            for word_id in word_ids:
                if word_id is None:
                    labels.append(-100)
                elif word_id != prev_word_id:
                    tag = tags[word_id] if word_id < len(tags) else "UNK"
                    labels.append(self.tag2id.get(tag, self.tag2id["UNK"]))
                else:
                    labels.append(-100)
                prev_word_id = word_id

            encoding["labels"] = labels
            return {k: torch.tensor(v) for k, v in encoding.items()}

    # Split data
    train_size = int(0.9 * len(df))
    train_df = df.iloc[:train_size]
    eval_df = df.iloc[train_size:]

    train_dataset = POSDataset(train_df, tokenizer, tag2id)
    eval_dataset = POSDataset(eval_df, tokenizer, tag2id)

    # Training
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )

    log.info(f"Training POS model: {base_model}, {epochs} epochs")
    trainer.train()
    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(str(output_dir / "best_model"))

    log.info(f"[green]✓[/green] POS model saved to {output_dir / 'best_model'}")
    return output_dir / "best_model"


# ─── Inference ───────────────────────────────────────────────────

def predict_pos(
    sentence: str,
    model_path: str | Path,
    device: str = "cpu",
) -> List[Dict[str, str]]:
    """Predict POS tags for a sentence using the trained model."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

    model_path = str(model_path)
    tagger = pipeline("token-classification", model=model_path, device=-1 if device == "cpu" else 0)
    results = tagger(sentence)
    return [{"word": r["word"], "pos": r["entity"], "score": r["score"]} for r in results]
