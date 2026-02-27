"""
A.2 — Hindi tokenization pipeline.

Uses Indic NLP Library tokenizer with multiprocessing, rule-based validation,
and optional LLM-based segmentation fallback.
"""
from __future__ import annotations

import multiprocessing as mp
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.core.hindi_utils import is_devanagari
from src.core.logger import get_logger
from src.core.storage import load_parquet, save_parquet

log = get_logger(__name__)


def _tokenize_indic(sentence: str) -> List[str]:
    """Tokenize a Hindi sentence using Indic NLP Library."""
    try:
        from indicnlp.tokenize import indic_tokenize

        tokens = list(indic_tokenize.trivial_tokenize(sentence, lang="hi"))
        return tokens
    except ImportError:
        # Fallback: simple whitespace + punctuation split
        import re
        tokens = re.findall(r"[\u0900-\u097F]+|[^\s\u0900-\u097F]+", sentence)
        return [t.strip() for t in tokens if t.strip()]


def _validate_token_boundaries(tokens: List[str]) -> List[str]:
    """Validate token boundaries using Devanagari heuristics.

    Checks:
    - Tokens shouldn't start/end with dependent vowel signs (matras)
    - Tokens shouldn't split conjuncts (halant + consonant)
    """
    validated = []
    # Devanagari dependent vowel marks (matras)
    matras = set(chr(c) for c in range(0x093E, 0x094D))
    halant = "\u094D"

    for i, token in enumerate(tokens):
        if not token:
            continue
        # Check if token starts with a matra (invalid boundary)
        if token[0] in matras:
            # Merge with previous token
            if validated:
                validated[-1] = validated[-1] + token
                continue
        # Check if previous token ends with halant (conjunct split)
        if validated and validated[-1].endswith(halant):
            validated[-1] = validated[-1] + token
            continue
        validated.append(token)

    return validated


def tokenize_sentence(sentence: str, validate: bool = True) -> List[str]:
    """Tokenize a single Hindi sentence with optional validation.

    Args:
        sentence: Input Hindi sentence
        validate: Whether to validate token boundaries

    Returns:
        List of tokens
    """
    tokens = _tokenize_indic(sentence)
    if validate:
        tokens = _validate_token_boundaries(tokens)
    return tokens


def _tokenize_chunk(sentences: List[str], validate: bool = True) -> List[List[str]]:
    """Tokenize a chunk of sentences (for multiprocessing)."""
    return [tokenize_sentence(s, validate=validate) for s in sentences]


def tokenize_corpus(
    input_path: str | Path,
    output_path: str | Path,
    batch_size: int = 10000,
    max_workers: int = 4,
    validate: bool = True,
    sentence_column: str = "sentence",
) -> pd.DataFrame:
    """Tokenize an entire corpus with multiprocessing.

    Args:
        input_path: Path to corpus Parquet file
        output_path: Output path for tokenized Parquet
        batch_size: Sentences per processing chunk
        max_workers: Number of parallel workers
        validate: Whether to validate token boundaries
        sentence_column: Column name containing sentences

    Returns:
        DataFrame with added 'tokens' and 'num_tokens' columns
    """
    log.info(f"Loading corpus from {input_path}...")
    df = load_parquet(input_path)
    sentences = df[sentence_column].tolist()
    total = len(sentences)
    log.info(f"Tokenizing {total:,} sentences with {max_workers} workers...")

    # Split into chunks
    chunks = [sentences[i : i + batch_size] for i in range(0, total, batch_size)]

    # Process with multiprocessing
    tokenize_fn = partial(_tokenize_chunk, validate=validate)

    if max_workers > 1 and total > batch_size:
        with mp.Pool(max_workers) as pool:
            results = pool.map(tokenize_fn, chunks)
    else:
        results = [tokenize_fn(chunk) for chunk in chunks]

    # Flatten results
    all_tokens = []
    for chunk_result in results:
        all_tokens.extend(chunk_result)

    # Add to DataFrame
    df["tokens"] = all_tokens
    df["num_tokens"] = [len(t) for t in all_tokens]

    # Compute stats
    avg_tokens = df["num_tokens"].mean()
    log.info(f"Average tokens per sentence: {avg_tokens:.1f}")

    save_parquet(df, output_path)
    log.info(f"[green]✓[/green] Tokenized corpus saved: {total:,} sentences → {output_path}")
    return df


def get_vocabulary(tokenized_df: pd.DataFrame) -> Dict[str, int]:
    """Extract vocabulary with frequencies from tokenized corpus."""
    from collections import Counter

    vocab: Counter = Counter()
    for tokens in tokenized_df["tokens"]:
        vocab.update(tokens)
    log.info(f"Vocabulary size: {len(vocab):,}")
    return dict(vocab)
