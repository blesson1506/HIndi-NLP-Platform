"""
B.4 — Text Classification Model (topic classification).

LLM zero-shot labeling + lightweight classifier training.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.core.agent_base import create_llm, invoke_llm_with_retry
from src.core.logger import get_logger
from src.core.storage import load_parquet, save_parquet

log = get_logger(__name__)

DEFAULT_CATEGORIES = ["news", "sports", "entertainment", "science", "politics", "education", "health"]


def llm_classify_batch(
    sentences: List[str],
    categories: List[str],
    llm=None,
    batch_size: int = 20,
) -> List[Dict[str, Any]]:
    """Classify sentences by topic using LLM zero-shot prompting."""
    if llm is None:
        llm = create_llm()

    results = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i : i + batch_size]
        prompt = (
            "Classify these Hindi sentences by topic.\n"
            f"Categories: {', '.join(categories)}\n"
            "For each sentence, return the most fitting category.\n"
            f"Sentences:\n" + "\n".join(f"{j}. {s}" for j, s in enumerate(batch)) +
            '\n\nReturn JSON array: [{"index": 0, "text": "...", "category": "...", "confidence": 0.0-1.0}]'
        )
        try:
            response = invoke_llm_with_retry(llm, prompt)
            json_str = response.strip()
            if json_str.startswith("```"):
                json_str = json_str.split("```")[1]
                if json_str.startswith("json"):
                    json_str = json_str[4:]
            batch_results = json.loads(json_str)
            results.extend(batch_results)
        except Exception as e:
            log.warning(f"Classification batch failed: {e}")

    return results


def generate_classification_labels(
    corpus_path: str | Path,
    output_path: str | Path,
    categories: Optional[List[str]] = None,
    sample_size: int = 5000,
) -> pd.DataFrame:
    """Label corpus sentences with topic categories via LLM."""
    categories = categories or DEFAULT_CATEGORIES
    df = load_parquet(corpus_path)
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)

    sentences = df["sentence"].tolist()
    labels = llm_classify_batch(sentences, categories)

    records = []
    for item in labels:
        cat = item.get("category", "")
        if cat in categories:
            records.append({
                "text": item.get("text", ""),
                "category": cat,
                "confidence": item.get("confidence", 0.5),
            })

    result = pd.DataFrame(records)
    save_parquet(result, output_path)
    log.info(f"[green]✓[/green] Classification labels: {len(result):,} → {output_path}")
    return result


def train_text_classifier(
    data_path: str | Path,
    output_dir: str | Path,
    categories: Optional[List[str]] = None,
    base_model: str = "ai4bharat/indic-bert",
    epochs: int = 3,
    batch_size: int = 16,
) -> Path:
    """Train a lightweight topic classifier."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer,
        Trainer, TrainingArguments,
    )
    from torch.utils.data import Dataset

    categories = categories or DEFAULT_CATEGORIES
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_parquet(data_path)
    label2id = {c: i for i, c in enumerate(categories)}
    id2label = {i: c for c, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=len(categories), id2label=id2label, label2id=label2id,
    )

    class TextDataset(Dataset):
        def __init__(self, dataframe):
            self.data = dataframe.reset_index(drop=True)

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            row = self.data.iloc[idx]
            enc = tokenizer(row["text"], truncation=True, max_length=128, padding="max_length")
            enc["labels"] = label2id.get(row["category"], 0)
            return {k: torch.tensor(v) for k, v in enc.items()}

    split = int(0.9 * len(df))
    args = TrainingArguments(
        output_dir=str(output_dir), num_train_epochs=epochs,
        per_device_train_batch_size=batch_size, evaluation_strategy="epoch",
        save_strategy="epoch", load_best_model_at_end=True, report_to="none",
    )

    trainer = Trainer(
        model=model, args=args,
        train_dataset=TextDataset(df.iloc[:split]),
        eval_dataset=TextDataset(df.iloc[split:]),
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(str(output_dir / "best_model"))

    log.info(f"[green]✓[/green] Text classifier saved to {output_dir / 'best_model'}")
    return output_dir / "best_model"
