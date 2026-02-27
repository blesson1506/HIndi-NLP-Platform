"""
B.3 — Sentiment Analysis Classifier.

Synthetic sentiment data generation via LLM, combined with
transfer learning on IndicBERT/XLM-R.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.core.agent_base import create_llm, invoke_llm_with_retry
from src.core.logger import get_logger
from src.core.storage import save_parquet, load_parquet

log = get_logger(__name__)

SENTIMENTS = ["positive", "negative", "neutral"]
DOMAINS = ["finance", "politics", "entertainment", "sports", "technology", "daily_life"]


def generate_sentiment_data(
    count_per_class: int = 500,
    domains: Optional[List[str]] = None,
    llm=None,
) -> pd.DataFrame:
    """Generate synthetic sentiment-labeled Hindi sentences."""
    if llm is None:
        llm = create_llm()
    domains = domains or DOMAINS

    records = []
    for sentiment in SENTIMENTS:
        for domain in domains:
            batch_size = max(count_per_class // len(domains), 10)
            prompt = (
                f"Generate {batch_size} Hindi sentences with {sentiment} sentiment about {domain}.\n"
                "Return JSON array: "
                f'[{{"text": "...", "sentiment": "{sentiment}", "domain": "{domain}"}}]'
            )
            try:
                response = invoke_llm_with_retry(llm, prompt)
                json_str = response.strip()
                if json_str.startswith("```"):
                    json_str = json_str.split("```")[1]
                    if json_str.startswith("json"):
                        json_str = json_str[4:]
                batch = json.loads(json_str)
                records.extend(batch)
            except Exception as e:
                log.warning(f"Sentiment gen failed ({sentiment}/{domain}): {e}")

            if len(records) % 100 == 0:
                log.info(f"  Generated {len(records)} sentiment samples")

    df = pd.DataFrame(records)
    log.info(f"Generated {len(df)} sentiment-labeled sentences")
    return df


def train_sentiment_model(
    data_path: str | Path,
    output_dir: str | Path,
    base_model: str = "ai4bharat/indic-bert",
    epochs: int = 3,
    learning_rate: float = 3e-5,
    batch_size: int = 16,
) -> Path:
    """Train sentiment classifier via transfer learning."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer,
        Trainer, TrainingArguments,
    )
    from torch.utils.data import Dataset

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_parquet(data_path)
    label2id = {s: i for i, s in enumerate(SENTIMENTS)}
    id2label = {i: s for s, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=len(SENTIMENTS), id2label=id2label, label2id=label2id,
    )

    class SentimentDataset(Dataset):
        def __init__(self, dataframe):
            self.data = dataframe.reset_index(drop=True)

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            row = self.data.iloc[idx]
            encoding = tokenizer(row["text"], truncation=True, max_length=128, padding="max_length")
            encoding["labels"] = label2id.get(row["sentiment"], 2)
            return {k: torch.tensor(v) for k, v in encoding.items()}

    # Stratified split
    train_df = df.groupby("sentiment", group_keys=False).apply(
        lambda x: x.sample(frac=0.9, random_state=42)
    )
    eval_df = df.drop(train_df.index)

    args = TrainingArguments(
        output_dir=str(output_dir), num_train_epochs=epochs,
        per_device_train_batch_size=batch_size, learning_rate=learning_rate,
        evaluation_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, report_to="none",
    )

    trainer = Trainer(
        model=model, args=args,
        train_dataset=SentimentDataset(train_df),
        eval_dataset=SentimentDataset(eval_df),
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(str(output_dir / "best_model"))

    log.info(f"[green]✓[/green] Sentiment model saved to {output_dir / 'best_model'}")
    return output_dir / "best_model"


def predict_sentiment(text: str, model_path: str | Path) -> Dict[str, Any]:
    """Predict sentiment for Hindi text."""
    from transformers import pipeline
    classifier = pipeline("text-classification", model=str(model_path))
    result = classifier(text)[0]
    return {"text": text, "sentiment": result["label"], "confidence": result["score"]}
