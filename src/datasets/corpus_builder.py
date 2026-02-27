"""
A.1 (cont.) — Corpus builder: rule-based cleaning, deduplication.

Works entirely OFFLINE using the Wikipedia data — no API calls needed.
Uses statistical and rule-based methods for quality filtering.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.core.hindi_utils import is_hindi_text, hindi_char_ratio, normalize_unicode
from src.core.logger import get_logger
from src.core.storage import load_parquet, load_parquet_dir, save_parquet

log = get_logger(__name__)


# ─── Rule-based Cleaning (no LLM needed) ────────────────────────

# Patterns to remove
_BOILERPLATE_PATTERNS = [
    re.compile(r"^(इन्हें भी देखें|बाहरी कड़ियाँ|सन्दर्भ|टिप्पणियाँ|संदर्भ).*", re.MULTILINE),
    re.compile(r"^(श्रेणी|Category):.*", re.MULTILINE),
    re.compile(r"\[\d+\]"),              # citation numbers [1], [2]
    re.compile(r"\(.*?[a-zA-Z].*?\)"),   # parenthetical English text
    re.compile(r"[=]{2,}"),              # remaining section headers
    re.compile(r"[|]"),                  # table remnants
    re.compile(r"\s{3,}"),              # excessive whitespace
]

_NUMBER_HEAVY_RE = re.compile(r"^\d[\d\s,.\-/]+$")
_SHORT_WORD_RE = re.compile(r"^\S{1,2}$")


def rule_based_clean(sentences: List[str], min_hindi_ratio: float = 0.6) -> List[str]:
    """Clean sentences using rule-based filters — NO API calls.

    Filters applied:
    1. Minimum Devanagari character ratio
    2. Boilerplate pattern removal
    3. Number-only line removal
    4. Minimum word count (3+)
    5. Maximum length cap (500 chars)
    6. Unicode normalization
    """
    cleaned = []
    for sent in sentences:
        # Normalize Unicode
        sent = normalize_unicode(sent)

        # Apply boilerplate pattern removal
        for pattern in _BOILERPLATE_PATTERNS:
            sent = pattern.sub("", sent)

        sent = sent.strip()

        # Skip empty or too short
        if len(sent) < 10:
            continue

        # Skip number-heavy lines
        if _NUMBER_HEAVY_RE.match(sent):
            continue

        # Check Hindi ratio
        if hindi_char_ratio(sent) < min_hindi_ratio:
            continue

        # Must have at least 3 words
        words = sent.split()
        if len(words) < 3:
            continue

        # Cap length
        if len(sent) > 500:
            continue

        cleaned.append(sent)

    log.info(f"Rule-based cleaning: {len(sentences):,} → {len(cleaned):,} sentences")
    return cleaned


# ─── Deduplication (all offline) ─────────────────────────────────

def deduplicate_exact(sentences: List[str]) -> List[str]:
    """Remove exact duplicate sentences preserving order."""
    seen = set()
    unique = []
    for s in sentences:
        normalized = s.strip().lower()
        if normalized not in seen:
            seen.add(normalized)
            unique.append(s)
    log.info(f"Exact dedup: {len(sentences):,} → {len(unique):,} unique")
    return unique


def deduplicate_minhash(
    sentences: List[str],
    threshold: float = 0.8,
    num_perm: int = 128,
) -> List[str]:
    """Remove near-duplicates using MinHash similarity (offline)."""
    if len(sentences) < 2:
        return sentences

    try:
        from datasketch import MinHash, MinHashLSH

        lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        unique = []

        for idx, sent in enumerate(sentences):
            m = MinHash(num_perm=num_perm)
            words = sent.split()
            for i in range(len(words) - 2):
                m.update(" ".join(words[i : i + 3]).encode("utf-8"))

            key = f"s_{idx}"
            result = lsh.query(m)
            if not result:
                lsh.insert(key, m)
                unique.append(sent)

        log.info(f"MinHash dedup: {len(sentences):,} → {len(unique):,} unique")
        return unique

    except ImportError:
        log.warning("datasketch not installed, using exact dedup only.")
        return deduplicate_exact(sentences)


# ─── Full Pipeline (100% offline) ───────────────────────────────

def build_corpus(
    raw_dir: str | Path,
    output_path: str | Path,
    deduplicate: bool = True,
    min_hindi_ratio: float = 0.6,
) -> pd.DataFrame:
    """Full corpus building pipeline — works entirely offline.

    Uses the Wikipedia dump data with rule-based cleaning
    and statistical deduplication. NO API calls.

    Args:
        raw_dir: Directory with raw Parquet shards from wiki_parser
        output_path: Output path for processed corpus
        deduplicate: Whether to run deduplication
        min_hindi_ratio: Minimum Devanagari character ratio

    Returns:
        Processed DataFrame
    """
    raw_dir = Path(raw_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load raw sentences from wiki parser output
    log.info("Loading raw sentences from Wikipedia data...")
    df = load_parquet_dir(raw_dir)
    sentences = df["sentence"].tolist()
    log.info(f"Loaded {len(sentences):,} raw sentences")

    # Rule-based cleaning (no API needed)
    log.info("Applying rule-based cleaning...")
    sentences = rule_based_clean(sentences, min_hindi_ratio=min_hindi_ratio)

    # Deduplication (all offline)
    if deduplicate:
        sentences = deduplicate_exact(sentences)
        if len(sentences) > 1000:
            sentences = deduplicate_minhash(sentences)

    # Build final DataFrame
    result = pd.DataFrame({
        "sentence": sentences,
        "sentence_id": range(len(sentences)),
    })

    save_parquet(result, output_path)
    log.info(f"[green]✓[/green] Corpus built: {len(result):,} sentences → {output_path}")
    return result
