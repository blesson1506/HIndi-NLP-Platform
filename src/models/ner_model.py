"""
B.2 — Named Entity Recognition Model (BIO tagging).

LLM-based entity extraction with BIO format validation,
distilled NER model training, and entity linking.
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

ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]
BIO_TAGS = ["O"] + [f"{prefix}-{etype}" for etype in ENTITY_TYPES for prefix in ("B", "I")]


def llm_extract_entities(sentence: str, llm=None) -> List[Dict[str, Any]]:
    """Extract named entities from a Hindi sentence using LLM."""
    if llm is None:
        llm = create_llm()

    prompt = (
        "Extract named entities from this Hindi sentence using BIO tagging.\n"
        f"Entity types: {', '.join(ENTITY_TYPES)} (Person, Location, Organization, Miscellaneous)\n"
        'Return JSON: {{"tokens": [{{"word": "...", "tag": "B-PER/I-PER/O/...", "confidence": 0.0-1.0}}]}}\n'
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
        tokens = result.get("tokens", [])
        return _validate_bio_tags(tokens)
    except Exception as e:
        log.warning(f"NER extraction failed: {e}")
        return [{"word": w, "tag": "O", "confidence": 0.0} for w in sentence.split()]


def _validate_bio_tags(tokens: List[Dict]) -> List[Dict]:
    """Validate and fix BIO tag consistency."""
    validated = []
    prev_entity = None
    for t in tokens:
        tag = t.get("tag", "O")
        # Fix I- without preceding B-
        if tag.startswith("I-"):
            entity_type = tag[2:]
            if prev_entity != entity_type:
                tag = f"B-{entity_type}"
        if tag.startswith("B-"):
            prev_entity = tag[2:]
        elif tag == "O":
            prev_entity = None
        validated.append({**t, "tag": tag})
    return validated


def generate_ner_silver_labels(
    corpus_path: str | Path,
    output_path: str | Path,
    sample_size: int = 3000,
) -> pd.DataFrame:
    """Generate silver NER labels using LLM."""
    df = load_parquet(corpus_path)
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)

    llm = create_llm()
    records = []
    for _, row in df.iterrows():
        sentence = row["sentence"]
        tokens = llm_extract_entities(sentence, llm)
        records.append({
            "sentence": sentence,
            "words": [t["word"] for t in tokens],
            "tags": [t["tag"] for t in tokens],
            "confidences": [t.get("confidence", 0.5) for t in tokens],
        })
        if len(records) % 100 == 0:
            log.info(f"  NER labeled {len(records):,}/{sample_size}")

    result = pd.DataFrame(records)
    save_parquet(result, output_path)
    log.info(f"[green]✓[/green] Silver NER labels: {len(result):,} → {output_path}")
    return result


def train_ner_model(
    labeled_path: str | Path,
    output_dir: str | Path,
    base_model: str = "xlm-roberta-base",
    epochs: int = 5,
    learning_rate: float = 2e-5,
    batch_size: int = 16,
) -> Path:
    """Train a distilled NER model on silver labels."""
    import torch
    from transformers import (
        AutoModelForTokenClassification, AutoTokenizer,
        Trainer, TrainingArguments,
    )
    from torch.utils.data import Dataset

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_parquet(labeled_path)
    tag2id = {tag: i for i, tag in enumerate(BIO_TAGS)}
    id2tag = {i: tag for tag, i in tag2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForTokenClassification.from_pretrained(
        base_model, num_labels=len(BIO_TAGS), id2label=id2tag, label2id=tag2id,
    )

    class NERDataset(Dataset):
        def __init__(self, dataframe):
            self.data = dataframe

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            row = self.data.iloc[idx]
            words = row["words"] if isinstance(row["words"], list) else json.loads(row["words"])
            tags = row["tags"] if isinstance(row["tags"], list) else json.loads(row["tags"])

            encoding = tokenizer(words, is_split_into_words=True,
                                 truncation=True, max_length=128, padding="max_length")
            labels = []
            for word_id in encoding.word_ids():
                if word_id is None:
                    labels.append(-100)
                else:
                    tag = tags[word_id] if word_id < len(tags) else "O"
                    labels.append(tag2id.get(tag, 0))
            encoding["labels"] = labels
            return {k: torch.tensor(v) for k, v in encoding.items()}

    split = int(0.9 * len(df))
    train_ds = NERDataset(df.iloc[:split])
    eval_ds = NERDataset(df.iloc[split:])

    args = TrainingArguments(
        output_dir=str(output_dir), num_train_epochs=epochs,
        per_device_train_batch_size=batch_size, learning_rate=learning_rate,
        evaluation_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, report_to="none",
    )

    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=eval_ds, tokenizer=tokenizer)
    trainer.train()
    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(str(output_dir / "best_model"))

    log.info(f"[green]✓[/green] NER model saved to {output_dir / 'best_model'}")
    return output_dir / "best_model"
