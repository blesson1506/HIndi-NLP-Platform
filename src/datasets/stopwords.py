"""
A.6 — Stop words list generation (fully offline).

Uses pure statistical analysis from the corpus — frequency thresholds,
entropy scoring, and a curated base list. NO API calls needed.
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd

from src.core.logger import get_logger
from src.core.storage import load_parquet, save_parquet

log = get_logger(__name__)

# ─── Curated Hindi stop words (comprehensive base set) ───────────
BASE_STOPWORDS = {
    # Pronouns
    "मैं", "मुझे", "मेरा", "मेरी", "मेरे", "हम", "हमें", "हमारा", "हमारी", "हमारे",
    "तू", "तुम", "तुम्हें", "तुम्हारा", "तुम्हारी", "आप", "आपका", "आपकी", "आपके",
    "वह", "वे", "उसे", "उसका", "उसकी", "उसके", "उन्हें", "उनका", "उनकी", "उनके",
    "यह", "ये", "इसे", "इसका", "इसकी", "इसके", "इन्हें", "इनका",
    "जो", "जिसे", "जिसका", "जिसकी", "जिसके", "कौन", "कोई", "कुछ", "सब",
    # Postpositions
    "का", "की", "के", "को", "में", "से", "पर", "तक", "द्वारा",
    "लिए", "लिये", "बारे", "साथ", "बाद", "पहले", "बीच", "ऊपर", "नीचे",
    "अंदर", "बाहर", "पास", "दौरान", "बिना", "सहित", "अनुसार",
    # Conjunctions
    "और", "या", "तथा", "एवं", "लेकिन", "परन्तु", "मगर", "किन्तु",
    "अगर", "यदि", "तो", "क्योंकि", "चूँकि", "जबकि", "हालांकि",
    "इसलिए", "अतः", "अतएव", "ताकि", "कि",
    # Auxiliary verbs
    "है", "हैं", "था", "थी", "थे", "थीं", "हो", "होता", "होती", "होते",
    "हुआ", "हुई", "हुए", "होगा", "होगी", "होंगे",
    "गया", "गई", "गए", "गये", "जाता", "जाती", "जाते",
    "रहा", "रही", "रहे", "रहेंगे",
    "सकता", "सकती", "सकते", "सकें",
    "करता", "करती", "करते", "किया", "किये",
    "दिया", "दिये", "दी", "लिया", "लिये", "ली",
    # Common adverbs / particles
    "भी", "ही", "तो", "न", "नहीं", "मत", "बहुत", "बस",
    "अभी", "कभी", "सदा", "हमेशा", "कब", "कहाँ", "कैसे", "क्यों",
    "यहाँ", "वहाँ", "अब", "तब", "जब", "फिर", "सिर्फ", "केवल",
    # Determiners / Quantifiers
    "एक", "दो", "तीन", "कई", "अनेक", "कम", "ज्यादा", "अधिक",
    "सभी", "हर", "प्रत्येक", "कुल", "अन्य", "दूसरा", "दूसरी",
    # Discourse markers
    "अर्थात", "यानी", "जैसे", "इत्यादि", "आदि", "वगैरह",
    # Verbs (common light verbs)
    "कर", "करके", "होकर", "जाकर", "ने",
}


def get_frequency_candidates(
    unigram_path: str | Path,
    percentile: float = 95,
) -> Set[str]:
    """Extract high-frequency word candidates from corpus statistics."""
    df = load_parquet(unigram_path)
    threshold = df["frequency"].quantile(percentile / 100)
    candidates = set(df[df["frequency"] >= threshold]["token"].tolist())
    log.info(f"Frequency candidates (top {100-percentile:.0f}%): {len(candidates)}")
    return candidates


def compute_entropy_scores(
    tokenized_path: str | Path,
    candidates: Set[str],
    token_column: str = "tokens",
) -> Dict[str, float]:
    """Compute context entropy for each candidate stop word.

    High entropy = appears in many diverse contexts = likely a function word / stop word.
    """
    df = load_parquet(tokenized_path)

    # Build right-context distributions
    right_contexts: Dict[str, Counter] = {w: Counter() for w in candidates}

    for tokens in df[token_column]:
        if not isinstance(tokens, list):
            continue
        for i, token in enumerate(tokens):
            if token in candidates and i + 1 < len(tokens):
                right_contexts[token][tokens[i + 1]] += 1

    # Compute entropy
    entropy_scores = {}
    for word, ctx_counter in right_contexts.items():
        total = sum(ctx_counter.values())
        if total == 0:
            entropy_scores[word] = 0.0
            continue
        entropy = -sum(
            (c / total) * math.log2(c / total)
            for c in ctx_counter.values()
            if c > 0
        )
        entropy_scores[word] = entropy

    return entropy_scores


def compute_idf_scores(
    tokenized_path: str | Path,
    candidates: Set[str],
    token_column: str = "tokens",
) -> Dict[str, float]:
    """Compute Inverse Document Frequency — low IDF = stop word candidate."""
    df = load_parquet(tokenized_path)
    total_docs = len(df)
    doc_freq: Counter = Counter()

    for tokens in df[token_column]:
        if isinstance(tokens, list):
            unique_tokens = set(tokens) & candidates
            doc_freq.update(unique_tokens)

    idf_scores = {}
    for word in candidates:
        df_count = doc_freq.get(word, 0)
        if df_count > 0:
            idf_scores[word] = math.log(total_docs / df_count)
        else:
            idf_scores[word] = float("inf")

    return idf_scores


def build_stopwords(
    unigram_path: str | Path,
    tokenized_path: str | Path,
    output_path: str | Path,
    frequency_percentile: float = 95,
    entropy_threshold: float = 0.3,
    use_llm: bool = False,  # Ignored — kept for API compat, always uses offline
) -> pd.DataFrame:
    """Build stop word list using PURE STATISTICAL methods — no API calls.

    Combines:
    1. Curated base Hindi stop words (150+ words)
    2. High-frequency candidates from corpus
    3. Context entropy scoring (high entropy = function word)
    4. IDF scoring (low IDF = appears everywhere = stop word)
    """
    # 1. Start with curated base set
    all_stopwords = {w: {"category": "curated", "source": "base"} for w in BASE_STOPWORDS}

    # 2. Frequency candidates
    freq_candidates = get_frequency_candidates(unigram_path, frequency_percentile)

    # 3. Entropy scoring
    entropy_scores = compute_entropy_scores(tokenized_path, freq_candidates)

    # 4. IDF scoring
    idf_scores = compute_idf_scores(tokenized_path, freq_candidates)

    # 5. Combine: high entropy + low IDF = stop word
    max_entropy = max(entropy_scores.values()) if entropy_scores else 1.0
    min_idf = min(idf_scores.values()) if idf_scores else 0.0
    max_idf = max(v for v in idf_scores.values() if v != float("inf")) if idf_scores else 1.0

    for word in freq_candidates:
        entropy = entropy_scores.get(word, 0.0)
        idf = idf_scores.get(word, max_idf)

        norm_entropy = entropy / max_entropy if max_entropy > 0 else 0
        norm_idf = 1.0 - ((idf - min_idf) / (max_idf - min_idf)) if max_idf > min_idf else 0

        # High entropy AND low IDF → stop word
        score = (norm_entropy + norm_idf) / 2
        if score >= entropy_threshold:
            if word not in all_stopwords:
                all_stopwords[word] = {
                    "category": "statistical",
                    "source": "frequency+entropy+idf",
                }

    # Build output DataFrame
    records = []
    for word, info in all_stopwords.items():
        records.append({
            "word": word,
            "category": info["category"],
            "source": info["source"],
            "entropy": entropy_scores.get(word, 0.0),
            "idf": idf_scores.get(word, 0.0),
        })

    df = pd.DataFrame(records).sort_values("entropy", ascending=False).reset_index(drop=True)
    save_parquet(df, output_path)
    log.info(f"[green]✓[/green] Stop words list: {len(df)} words → {output_path}")
    return df
