"""
Text processing utilities — sentence splitting, cleaning pipelines.
"""
from __future__ import annotations

import re
from typing import Callable, List, Optional

from src.core.hindi_utils import clean_hindi_text, is_valid_hindi_sentence, split_sentences


class TextProcessor:
    """Configurable text processing pipeline."""

    def __init__(
        self,
        min_sentence_length: int = 5,
        max_sentence_length: int = 500,
        hindi_ratio_threshold: float = 0.6,
        custom_filters: Optional[List[Callable[[str], bool]]] = None,
    ):
        self.min_sentence_length = min_sentence_length
        self.max_sentence_length = max_sentence_length
        self.hindi_ratio_threshold = hindi_ratio_threshold
        self.custom_filters = custom_filters or []

    def process_text(self, raw_text: str) -> List[str]:
        """Clean text and extract valid Hindi sentences."""
        cleaned = clean_hindi_text(raw_text)
        sentences = split_sentences(cleaned)
        return [
            s for s in sentences
            if self._is_valid(s)
        ]

    def _is_valid(self, sentence: str) -> bool:
        """Apply all validation rules."""
        if not is_valid_hindi_sentence(
            sentence,
            min_length=self.min_sentence_length,
            max_length=self.max_sentence_length,
            min_hindi_ratio=self.hindi_ratio_threshold,
        ):
            return False
        return all(f(sentence) for f in self.custom_filters)

    def process_batch(self, texts: List[str]) -> List[str]:
        """Process multiple texts and return all valid sentences."""
        results = []
        for text in texts:
            results.extend(self.process_text(text))
        return results
