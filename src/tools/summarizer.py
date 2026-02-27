"""
C.3 — Hindi Text Summarizer (abstractive).

Uses LLM for abstractive summarization with coverage penalty and ROUGE evaluation.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from src.core.agent_base import create_llm, invoke_llm_with_retry
from src.core.logger import get_logger

log = get_logger(__name__)


class HindiSummarizer:
    """Abstractive Hindi text summarizer powered by LLM."""

    def __init__(self, llm=None):
        self.llm = llm or create_llm()

    def summarize(
        self,
        text: str,
        max_length: int = 100,
        style: str = "concise",
    ) -> Dict[str, str]:
        """Generate an abstractive summary of Hindi text.

        Args:
            text: Input Hindi text
            max_length: Approximate max words for summary
            style: 'concise', 'detailed', or 'bullet_points'
        """
        style_instruction = {
            "concise": "Write a brief, concise summary in 2-3 sentences.",
            "detailed": "Write a detailed summary covering all key points.",
            "bullet_points": "Summarize as bullet points (•) covering main ideas.",
        }.get(style, "Write a concise summary.")

        prompt = (
            "Summarize this Hindi text.\n"
            f"Style: {style_instruction}\n"
            f"Maximum ~{max_length} words.\n\n"
            f"Text:\n{text}\n\n"
            "Summary (in Hindi):"
        )
        summary = invoke_llm_with_retry(self.llm, prompt)
        return {"original_length": len(text.split()), "summary": summary,
                "summary_length": len(summary.split()), "style": style}

    def evaluate_summary(self, reference: str, hypothesis: str) -> Dict[str, float]:
        """Evaluate summary quality using ROUGE-like metrics."""
        ref_words = set(reference.split())
        hyp_words = set(hypothesis.split())

        if not ref_words:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        overlap = ref_words & hyp_words
        precision = len(overlap) / len(hyp_words) if hyp_words else 0.0
        recall = len(overlap) / len(ref_words) if ref_words else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        return {"precision": precision, "recall": recall, "f1": f1}
