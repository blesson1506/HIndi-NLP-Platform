"""
A.3–A.5 — N-gram frequency computation (unigram, bigram, trigram).

Optimized with streaming aggregation, PMI scoring,
conditional probabilities, and Zipf analysis.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.core.logger import get_logger
from src.core.storage import load_parquet, save_parquet

log = get_logger(__name__)


# ─── Core N-gram Counting ────────────────────────────────────────

def count_ngrams(
    tokenized_series: pd.Series,
    n: int = 1,
    min_frequency: int = 2,
) -> Counter:
    """Count n-grams from a series of token lists.

    Args:
        tokenized_series: Pandas Series of List[str] token lists
        n: N-gram order (1=unigram, 2=bigram, 3=trigram)
        min_frequency: Minimum count to retain

    Returns:
        Counter of n-gram → frequency
    """
    counter: Counter = Counter()
    for tokens in tokenized_series:
        if not isinstance(tokens, list) or len(tokens) < n:
            continue
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i : i + n])
            counter[ngram] = counter.get(ngram, 0) + 1

    # Prune low-frequency
    if min_frequency > 1:
        original = len(counter)
        counter = Counter({k: v for k, v in counter.items() if v >= min_frequency})
        log.info(f"{n}-gram pruning: {original:,} → {len(counter):,} (min_freq={min_frequency})")

    return counter


def ngrams_to_dataframe(counter: Counter, n: int = 1) -> pd.DataFrame:
    """Convert n-gram counter to sorted DataFrame."""
    if n == 1:
        data = [{"token": k[0], "frequency": v} for k, v in counter.items()]
        df = pd.DataFrame(data).sort_values("frequency", ascending=False).reset_index(drop=True)
        df["rank"] = range(1, len(df) + 1)
        df["log_frequency"] = np.log10(df["frequency"].clip(lower=1))
        df["log_rank"] = np.log10(df["rank"])
    elif n == 2:
        data = [
            {"word1": k[0], "word2": k[1], "bigram": f"{k[0]} {k[1]}", "frequency": v}
            for k, v in counter.items()
        ]
        df = pd.DataFrame(data).sort_values("frequency", ascending=False).reset_index(drop=True)
    else:
        data = [
            {
                "word1": k[0], "word2": k[1], "word3": k[2],
                "trigram": f"{k[0]} {k[1]} {k[2]}",
                "frequency": v,
            }
            for k, v in counter.items()
        ]
        df = pd.DataFrame(data).sort_values("frequency", ascending=False).reset_index(drop=True)

    return df


# ─── Zipf Analysis (Unigrams) ───────────────────────────────────

def zipf_analysis(unigram_df: pd.DataFrame) -> Dict[str, float]:
    """Compute Zipf distribution statistics for unigram frequencies.

    Returns:
        Dict with slope, R², and fit parameters
    """
    from scipy import stats

    df = unigram_df[unigram_df["frequency"] > 0].copy()
    log_rank = np.log10(df["rank"].values)
    log_freq = np.log10(df["frequency"].values)

    slope, intercept, r_value, p_value, std_err = stats.linregress(log_rank, log_freq)

    result = {
        "zipf_slope": slope,
        "zipf_intercept": intercept,
        "r_squared": r_value ** 2,
        "p_value": p_value,
        "vocabulary_size": len(df),
        "total_tokens": int(df["frequency"].sum()),
    }
    log.info(f"Zipf analysis: slope={slope:.3f}, R²={r_value**2:.4f}")
    return result


# ─── PMI Scoring (Bigrams) ──────────────────────────────────────

def compute_pmi(
    bigram_counter: Counter,
    unigram_counter: Counter,
    total_tokens: int,
) -> Dict[Tuple[str, str], float]:
    """Compute Pointwise Mutual Information for bigrams.

    PMI(x,y) = log2(P(x,y) / (P(x) * P(y)))

    Args:
        bigram_counter: Bigram frequencies
        unigram_counter: Unigram frequencies
        total_tokens: Total token count

    Returns:
        Dict of bigram → PMI score
    """
    pmi_scores = {}
    total_bigrams = sum(bigram_counter.values())

    for (w1, w2), freq in bigram_counter.items():
        p_xy = freq / total_bigrams
        p_x = unigram_counter.get((w1,), 0) / total_tokens
        p_y = unigram_counter.get((w2,), 0) / total_tokens

        if p_x > 0 and p_y > 0:
            pmi = math.log2(p_xy / (p_x * p_y))
            pmi_scores[(w1, w2)] = pmi

    log.info(f"Computed PMI for {len(pmi_scores):,} bigrams")
    return pmi_scores


def add_pmi_to_bigrams(
    bigram_df: pd.DataFrame,
    unigram_counter: Counter,
    total_tokens: int,
    pmi_threshold: float = 2.0,
) -> pd.DataFrame:
    """Add PMI scores to bigram DataFrame and filter by threshold."""
    bigram_counter = Counter()
    for _, row in bigram_df.iterrows():
        bigram_counter[(row["word1"], row["word2"])] = row["frequency"]

    pmi_scores = compute_pmi(bigram_counter, unigram_counter, total_tokens)

    bigram_df["pmi"] = bigram_df.apply(
        lambda r: pmi_scores.get((r["word1"], r["word2"]), 0.0), axis=1
    )

    significant = bigram_df[bigram_df["pmi"] >= pmi_threshold]
    log.info(
        f"Bigrams with PMI ≥ {pmi_threshold}: {len(significant):,}/{len(bigram_df):,}"
    )
    return bigram_df


# ─── Conditional Probabilities (Trigrams) ────────────────────────

def compute_conditional_probs(
    trigram_counter: Counter,
    bigram_counter: Counter,
) -> Dict[Tuple[str, str, str], float]:
    """Compute P(w3 | w1, w2) for trigrams.

    Returns:
        Dict of trigram → conditional probability
    """
    probs = {}
    for (w1, w2, w3), tri_freq in trigram_counter.items():
        bi_freq = bigram_counter.get((w1, w2), 0)
        if bi_freq > 0:
            probs[(w1, w2, w3)] = tri_freq / bi_freq
    log.info(f"Computed conditional probabilities for {len(probs):,} trigrams")
    return probs


# ─── Full Pipeline ───────────────────────────────────────────────

def build_ngram_frequencies(
    tokenized_path: str | Path,
    output_dir: str | Path,
    min_frequency: int = 2,
    pmi_threshold: float = 2.0,
    token_column: str = "tokens",
) -> Dict[str, pd.DataFrame]:
    """Full n-gram pipeline: compute uni/bi/trigram frequencies.

    Args:
        tokenized_path: Path to tokenized corpus Parquet
        output_dir: Output directory for frequency files
        min_frequency: Minimum n-gram frequency
        pmi_threshold: PMI threshold for significant bigrams

    Returns:
        Dict with 'unigrams', 'bigrams', 'trigrams' DataFrames
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading tokenized corpus...")
    df = load_parquet(tokenized_path)
    tokens_series = df[token_column]

    results = {}

    # Unigrams
    log.info("Computing unigram frequencies...")
    uni_counter = count_ngrams(tokens_series, n=1, min_frequency=min_frequency)
    uni_df = ngrams_to_dataframe(uni_counter, n=1)
    save_parquet(uni_df, output_dir / "unigrams.parquet")
    results["unigrams"] = uni_df
    total_tokens = int(uni_df["frequency"].sum())
    log.info(f"  Vocabulary: {len(uni_df):,}  |  Total tokens: {total_tokens:,}")

    # Bigrams
    log.info("Computing bigram frequencies...")
    bi_counter = count_ngrams(tokens_series, n=2, min_frequency=min_frequency)
    bi_df = ngrams_to_dataframe(bi_counter, n=2)
    bi_df = add_pmi_to_bigrams(bi_df, uni_counter, total_tokens, pmi_threshold)
    save_parquet(bi_df, output_dir / "bigrams.parquet")
    results["bigrams"] = bi_df
    log.info(f"  Bigrams: {len(bi_df):,}")

    # Trigrams
    log.info("Computing trigram frequencies...")
    tri_counter = count_ngrams(tokens_series, n=3, min_frequency=min_frequency)
    tri_df = ngrams_to_dataframe(tri_counter, n=3)
    save_parquet(tri_df, output_dir / "trigrams.parquet")
    results["trigrams"] = tri_df
    log.info(f"  Trigrams: {len(tri_df):,}")

    log.info(f"[green]✓[/green] N-gram frequencies saved to {output_dir}")
    return results
