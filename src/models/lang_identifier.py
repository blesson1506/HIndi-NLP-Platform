"""
B.5 — Language Identification Model.

Code-mixed Hindi-English detection with synthetic data generation
and character n-gram / CNN classification.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.core.agent_base import create_llm, invoke_llm_with_retry
from src.core.logger import get_logger
from src.core.storage import save_parquet, load_parquet

log = get_logger(__name__)

LANGUAGES = ["hindi", "english", "code_mixed"]


def generate_code_mixed_data(
    count: int = 1000,
    llm=None,
) -> pd.DataFrame:
    """Generate synthetic code-mixed Hindi-English sentences via LLM."""
    if llm is None:
        llm = create_llm()

    records = []
    # Pure Hindi
    prompt_hi = (
        f"Generate {count // 3} natural Hindi sentences (no English words).\n"
        'Return JSON array: [{{"text": "...", "language": "hindi"}}]'
    )
    # Pure English
    prompt_en = (
        f"Generate {count // 3} natural English sentences about Indian topics.\n"
        'Return JSON array: [{{"text": "...", "language": "english"}}]'
    )
    # Code-mixed
    prompt_mix = (
        f"Generate {count // 3} code-mixed Hindi-English sentences with varying mixing ratios.\n"
        "Examples: 'मुझे यह movie बहुत पसंद आई', 'Office से आने के बाद dinner करेंगे'\n"
        'Return JSON array: [{{"text": "...", "language": "code_mixed"}}]'
    )

    for prompt in [prompt_hi, prompt_en, prompt_mix]:
        try:
            response = invoke_llm_with_retry(llm, prompt)
            json_str = response.strip()
            if json_str.startswith("```"):
                json_str = json_str.split("```")[1]
                if json_str.startswith("json"):
                    json_str = json_str[4:]
            records.extend(json.loads(json_str))
        except Exception as e:
            log.warning(f"Code-mixed generation failed: {e}")

    df = pd.DataFrame(records)
    log.info(f"Generated {len(df)} language ID samples")
    return df


def train_language_identifier(
    data_path: str | Path,
    output_dir: str | Path,
    ngram_range: tuple = (1, 4),
    max_features: int = 50000,
) -> Path:
    """Train a character n-gram language identifier.

    Uses TF-IDF char n-grams + logistic regression for fast inference.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline
    import joblib

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_parquet(data_path)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb", ngram_range=ngram_range,
            max_features=max_features, sublinear_tf=True,
        )),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")),
    ])

    X = df["text"].values
    y = df["language"].values

    # Cross-validation
    scores = cross_val_score(pipeline, X, y, cv=5, scoring="f1_macro")
    log.info(f"Language ID cross-val F1: {scores.mean():.4f} ± {scores.std():.4f}")

    # Train on full data
    pipeline.fit(X, y)
    model_path = output_dir / "lang_id_model.joblib"
    joblib.dump(pipeline, model_path)

    log.info(f"[green]✓[/green] Language ID model saved to {model_path}")
    return model_path


def detect_language(text: str, model_path: str | Path) -> Dict[str, Any]:
    """Detect language of input text."""
    import joblib
    model = joblib.load(model_path)
    prediction = model.predict([text])[0]
    probas = model.predict_proba([text])[0]
    return {
        "text": text,
        "language": prediction,
        "probabilities": dict(zip(model.classes_, probas.tolist())),
    }
