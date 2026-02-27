"""
A.9 — N-gram language model / LLM perplexity wrapper.

Provides a KenLM-compatible interface backed by LLM perplexity scoring
with caching, batching, and held-out evaluation.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.core.agent_base import create_llm, invoke_llm_with_retry
from src.core.logger import get_logger
from src.core.storage import load_parquet

log = get_logger(__name__)


class HindiLanguageModel:
    """Language model interface wrapping LLM for perplexity and generation."""

    def __init__(self, llm=None, cache_enabled: bool = True):
        self.llm = llm or create_llm(temperature=0.0)
        self.cache_enabled = cache_enabled
        self._cache: Dict[str, float] = {}

    def log_probability(self, sentence: str) -> float:
        """Estimate log probability of a sentence via LLM.

        Uses the LLM to score how natural/likely a sentence is,
        mapping the response to a log probability estimate.
        """
        if self.cache_enabled and sentence in self._cache:
            return self._cache[sentence]

        prompt = (
            "Rate the naturalness of this Hindi sentence on a scale of 0-100.\n"
            "0 = completely ungrammatical/nonsensical\n"
            "100 = perfectly natural Hindi\n"
            f"Sentence: {sentence}\n"
            "Return ONLY a number."
        )
        try:
            response = invoke_llm_with_retry(self.llm, prompt, max_retries=2)
            score = float(response.strip().split()[0]) / 100.0
            log_prob = math.log(max(score, 1e-10))
        except Exception:
            log_prob = -10.0  # Default low probability

        if self.cache_enabled:
            self._cache[sentence] = log_prob
        return log_prob

    def perplexity(self, sentences: List[str]) -> float:
        """Compute perplexity over a list of sentences.

        PP = exp(-1/N * sum(log P(s_i)))
        """
        total_log_prob = 0.0
        total_words = 0
        for sent in sentences:
            lp = self.log_probability(sent)
            words = len(sent.split())
            total_log_prob += lp * words
            total_words += words

        if total_words == 0:
            return float("inf")

        avg_log_prob = total_log_prob / total_words
        return math.exp(-avg_log_prob)

    def generate(self, prompt: str, max_tokens: int = 100) -> str:
        """Generate Hindi text continuation."""
        full_prompt = (
            f"Continue this Hindi text naturally:\n{prompt}\n"
            "Write only in Hindi. Keep the style consistent."
        )
        return invoke_llm_with_retry(self.llm, full_prompt)

    def score_batch(self, sentences: List[str]) -> List[float]:
        """Score a batch of sentences for naturalness."""
        return [self.log_probability(s) for s in sentences]


def evaluate_language_model(
    model: HindiLanguageModel,
    test_path: str | Path,
    sentence_column: str = "sentence",
    sample_size: int = 500,
) -> Dict[str, float]:
    """Evaluate language model on held-out data.

    Returns:
        Dict with perplexity and other metrics
    """
    df = load_parquet(test_path)
    sentences = df[sentence_column].tolist()

    if len(sentences) > sample_size:
        indices = np.random.choice(len(sentences), sample_size, replace=False)
        sentences = [sentences[i] for i in indices]

    log.info(f"Evaluating LM on {len(sentences)} sentences...")
    perplexity = model.perplexity(sentences)
    scores = model.score_batch(sentences)

    results = {
        "perplexity": perplexity,
        "mean_log_prob": float(np.mean(scores)),
        "std_log_prob": float(np.std(scores)),
        "num_sentences": len(sentences),
    }
    log.info(f"LM evaluation: perplexity={perplexity:.2f}")
    return results
