"""
C.4 — Hindi Spell Checker & Corrector.

Hybrid correction using dictionary lookup + LLM contextual correction.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from src.core.agent_base import create_llm, invoke_llm_with_retry
from src.core.logger import get_logger
from src.core.storage import load_parquet

log = get_logger(__name__)


class HindiSpellChecker:
    """Spell checker combining dictionary + LLM contextual correction."""

    def __init__(
        self,
        unigram_path: Optional[str | Path] = None,
        min_frequency: int = 3,
        llm=None,
    ):
        self.dictionary: Set[str] = set()
        self.llm = llm

        if unigram_path:
            df = load_parquet(unigram_path)
            self.dictionary = set(df[df["frequency"] >= min_frequency]["token"].tolist())
            log.info(f"Loaded dictionary: {len(self.dictionary):,} words")

    def check_word(self, word: str) -> bool:
        """Check if a word is in the dictionary."""
        return word in self.dictionary

    def find_errors(self, sentence: str) -> List[Dict[str, Any]]:
        """Find potential spelling errors in a sentence."""
        words = sentence.split()
        errors = []
        for i, word in enumerate(words):
            if not self.check_word(word) and len(word) > 1:
                errors.append({"word": word, "index": i, "position": i})
        return errors

    def correct_with_llm(self, sentence: str) -> Dict[str, Any]:
        """Use LLM for contextual spell correction."""
        if self.llm is None:
            self.llm = create_llm()

        prompt = (
            "Correct any spelling errors in this Hindi sentence.\n"
            "Preserve the original meaning and only fix misspellings.\n"
            f"Sentence: {sentence}\n"
            'Return JSON: {{"original": "...", "corrected": "...", '
            '"corrections": [{{"word": "...", "correction": "...", "reason": "..."}}]}}'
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
            return {"original": sentence, "corrected": sentence, "corrections": []}

    def correct(self, sentence: str, use_llm: bool = True) -> Dict[str, Any]:
        """Full spell check + correction pipeline."""
        errors = self.find_errors(sentence)

        if not errors:
            return {"original": sentence, "corrected": sentence,
                    "corrections": [], "method": "none"}

        if use_llm:
            result = self.correct_with_llm(sentence)
            result["method"] = "llm"
            return result

        return {"original": sentence, "corrected": sentence,
                "corrections": errors, "method": "dictionary_only"}
