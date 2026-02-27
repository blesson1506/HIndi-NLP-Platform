"""
D.1 — Hindi Text Readability Analyzer.

Combines LLM readability scoring with traditional metrics (sentence length,
vocabulary complexity, type-token ratio).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from src.core.agent_base import create_llm, invoke_llm_with_retry
from src.core.hindi_utils import split_sentences
from src.core.logger import get_logger

log = get_logger(__name__)


def compute_readability_metrics(text: str) -> Dict[str, float]:
    """Compute traditional readability metrics for Hindi text."""
    sentences = split_sentences(text)
    words = text.split()
    unique_words = set(words)

    num_sentences = max(len(sentences), 1)
    num_words = max(len(words), 1)

    avg_sentence_length = num_words / num_sentences
    avg_word_length = np.mean([len(w) for w in words]) if words else 0
    type_token_ratio = len(unique_words) / num_words

    # Character-level stats
    total_chars = sum(len(w) for w in words)
    long_words = [w for w in words if len(w) > 6]  # 6+ chars = complex for Hindi

    return {
        "num_sentences": num_sentences,
        "num_words": num_words,
        "num_unique_words": len(unique_words),
        "avg_sentence_length": round(avg_sentence_length, 2),
        "avg_word_length": round(avg_word_length, 2),
        "type_token_ratio": round(type_token_ratio, 4),
        "long_word_ratio": round(len(long_words) / num_words, 4),
        "total_characters": total_chars,
    }


def llm_readability_score(text: str, llm=None) -> Dict[str, Any]:
    """Get LLM-based readability assessment."""
    if llm is None:
        llm = create_llm()

    prompt = (
        "Analyze the readability of this Hindi text on these dimensions:\n"
        "1. vocabulary_difficulty (1-10): How complex is the vocabulary?\n"
        "2. morphological_complexity (1-10): How complex are the word forms?\n"
        "3. syntactic_depth (1-10): How complex is the sentence structure?\n"
        "4. overall_readability (1-10): Overall ease of reading (10=easiest)\n"
        "5. target_audience: Who can read this? (child/teen/adult/expert)\n\n"
        f"Text:\n{text[:1500]}\n\n"
        'Return JSON: {{"vocabulary_difficulty": N, "morphological_complexity": N, '
        '"syntactic_depth": N, "overall_readability": N, "target_audience": "..."}}'
    )

    try:
        response = invoke_llm_with_retry(llm, prompt)
        import json
        json_str = response.strip()
        if json_str.startswith("```"):
            json_str = json_str.split("```")[1]
            if json_str.startswith("json"):
                json_str = json_str[4:]
        return json.loads(json_str)
    except Exception:
        return {"overall_readability": 5, "target_audience": "unknown"}


def analyze_readability(text: str) -> Dict[str, Any]:
    """Full readability analysis combining traditional + LLM metrics."""
    metrics = compute_readability_metrics(text)
    llm_scores = llm_readability_score(text)
    return {**metrics, **llm_scores}
