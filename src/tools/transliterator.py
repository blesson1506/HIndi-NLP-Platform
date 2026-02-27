"""
C.9 — Hindi Transliteration Tool.

Seq2seq transliteration service with batch conversions and confidence scoring.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.agent_base import create_llm, invoke_llm_with_retry
from src.core.hindi_utils import is_hindi_text
from src.core.logger import get_logger

log = get_logger(__name__)


class HindiTransliterator:
    """Transliteration service for Hindi↔Roman script conversion."""

    def __init__(self, llm=None):
        self.llm = llm or create_llm()

    def transliterate(self, text: str, direction: Optional[str] = None) -> Dict[str, Any]:
        """Transliterate text between Hindi and Roman scripts.

        Args:
            text: Input text
            direction: 'hindi_to_roman' or 'roman_to_hindi' (auto-detected if None)
        """
        if direction is None:
            direction = "hindi_to_roman" if is_hindi_text(text) else "roman_to_hindi"

        if direction == "hindi_to_roman":
            prompt = (
                f"Transliterate this Hindi text to Roman/Latin script: \"{text}\"\n"
                "Preserve pronunciation accurately. Use standard ITRANS-like scheme.\n"
                'Return JSON: {{"input": "...", "output": "...", "scheme": "ITRANS"}}'
            )
        else:
            prompt = (
                f"Transliterate this Roman text to Hindi (Devanagari): \"{text}\"\n"
                'Return JSON: {{"input": "...", "output": "...", "confidence": 0.0-1.0}}'
            )

        try:
            response = invoke_llm_with_retry(self.llm, prompt)
            import json
            json_str = response.strip()
            if json_str.startswith("```"):
                json_str = json_str.split("```")[1]
                if json_str.startswith("json"):
                    json_str = json_str[4:]
            return json.loads(json_str)
        except Exception:
            return {"input": text, "output": text, "error": "Transliteration failed"}

    def transliterate_batch(self, texts: List[str], direction: str) -> List[Dict]:
        """Batch transliteration."""
        return [self.transliterate(t, direction) for t in texts]
