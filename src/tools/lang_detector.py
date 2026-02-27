"""
C.8 — Hindi Language Detector.

Token-level language detection for code-mixed Hindi-English text.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.hindi_utils import is_devanagari, is_hindi_text
from src.core.logger import get_logger

log = get_logger(__name__)


def detect_language_simple(text: str) -> Dict[str, Any]:
    """Rule-based language detection using script analysis."""
    if not text.strip():
        return {"text": text, "language": "unknown", "confidence": 0.0}

    from src.core.hindi_utils import hindi_char_ratio
    ratio = hindi_char_ratio(text)

    if ratio > 0.7:
        return {"text": text, "language": "hindi", "confidence": ratio}
    elif ratio < 0.2:
        return {"text": text, "language": "english", "confidence": 1.0 - ratio}
    else:
        return {"text": text, "language": "code_mixed", "confidence": 1.0 - abs(ratio - 0.5)}


def detect_token_languages(text: str) -> List[Dict[str, str]]:
    """Detect language at token level for code-mixed text."""
    tokens = text.split()
    results = []
    for token in tokens:
        hindi_chars = sum(1 for c in token if is_devanagari(c))
        total_alpha = sum(1 for c in token if c.isalpha())

        if total_alpha == 0:
            lang = "other"
        elif hindi_chars / max(total_alpha, 1) > 0.5:
            lang = "hindi"
        else:
            lang = "english"

        results.append({"token": token, "language": lang})
    return results


def detect_with_model(text: str, model_path: str | Path) -> Dict[str, Any]:
    """Detect language using trained model (from B.5)."""
    from src.models.lang_identifier import detect_language
    return detect_language(text, model_path)


class LanguageDetector:
    """Language detection service with model and rule-based fallbacks."""

    def __init__(self, model_path: Optional[str | Path] = None):
        self.model_path = model_path
        self.model = None
        if model_path and Path(model_path).exists():
            import joblib
            self.model = joblib.load(model_path)
            log.info(f"Language detector loaded from {model_path}")

    def detect(self, text: str) -> Dict[str, Any]:
        if self.model:
            prediction = self.model.predict([text])[0]
            probas = self.model.predict_proba([text])[0]
            return {
                "text": text,
                "language": prediction,
                "probabilities": dict(zip(self.model.classes_, probas.tolist())),
            }
        return detect_language_simple(text)

    def detect_tokens(self, text: str) -> List[Dict[str, str]]:
        return detect_token_languages(text)
