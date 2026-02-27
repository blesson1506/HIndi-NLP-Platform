"""
A.10 — Morphological analyzer resources.

Uses LLM to analyze Hindi word morphology with JSON schema output,
then builds training data for a lightweight sequence tagger.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.core.agent_base import create_llm, invoke_llm_with_retry
from src.core.logger import get_logger
from src.core.storage import load_parquet, save_parquet

log = get_logger(__name__)


MORPHOLOGY_SCHEMA = {
    "word": "str",
    "root": "str",
    "morphemes": [{"form": "str", "meaning": "str", "category": "prefix|suffix|root|inflection"}],
    "pos": "str",
    "gender": "masculine|feminine|neuter|none",
    "number": "singular|plural|none",
    "case": "nominative|accusative|dative|genitive|locative|instrumental|vocative|none",
}


def analyze_word_morphology(
    word: str,
    llm=None,
) -> Dict[str, Any]:
    """Analyze morphemes of a Hindi word using LLM.

    Args:
        word: Hindi word to analyze

    Returns:
        Structured morphological analysis
    """
    if llm is None:
        llm = create_llm()

    prompt = (
        f'Analyze the morphemes of this Hindi word: "{word}"\n'
        "Return JSON with this schema:\n"
        "{\n"
        '  "word": "original word",\n'
        '  "root": "root/stem form",\n'
        '  "morphemes": [{"form": "...", "meaning": "...", "category": "prefix|suffix|root|inflection"}],\n'
        '  "pos": "noun|verb|adjective|adverb|postposition|pronoun|other",\n'
        '  "gender": "masculine|feminine|neuter|none",\n'
        '  "number": "singular|plural|none",\n'
        '  "case": "nominative|accusative|dative|genitive|locative|instrumental|vocative|none"\n'
        "}\n"
        "Return ONLY valid JSON."
    )

    try:
        response = invoke_llm_with_retry(llm, prompt)
        json_str = response.strip()
        if json_str.startswith("```"):
            json_str = json_str.split("```")[1]
            if json_str.startswith("json"):
                json_str = json_str[4:]
        return json.loads(json_str)
    except Exception as e:
        log.warning(f"Morphology analysis failed for '{word}': {e}")
        return {"word": word, "root": word, "morphemes": [], "pos": "unknown",
                "gender": "none", "number": "none", "case": "none"}


def analyze_word_batch(
    words: List[str],
    llm=None,
    batch_size: int = 10,
) -> List[Dict[str, Any]]:
    """Analyze morphology for a batch of words.

    Args:
        words: List of Hindi words
        llm: LLM instance
        batch_size: Words per LLM call

    Returns:
        List of morphological analyses
    """
    if llm is None:
        llm = create_llm()

    results = []
    for i in range(0, len(words), batch_size):
        batch = words[i : i + batch_size]
        prompt = (
            "Analyze the morphemes of these Hindi words.\n"
            "For each word, return a JSON object with: word, root, morphemes, pos, gender, number, case.\n"
            f"Words: {json.dumps(batch, ensure_ascii=False)}\n"
            "Return a JSON array of analysis objects."
        )

        try:
            response = invoke_llm_with_retry(llm, prompt)
            json_str = response.strip()
            if json_str.startswith("```"):
                json_str = json_str.split("```")[1]
                if json_str.startswith("json"):
                    json_str = json_str[4:]
            batch_results = json.loads(json_str)
            results.extend(batch_results)
        except Exception as e:
            log.warning(f"Batch morphology failed: {e}")
            for w in batch:
                results.append(analyze_word_morphology(w, llm))

        log.info(f"  Analyzed {min(i + batch_size, len(words)):,}/{len(words):,} words")

    return results


def build_morphology_dataset(
    unigram_path: str | Path,
    output_path: str | Path,
    num_words: int = 5000,
    min_frequency: int = 10,
) -> pd.DataFrame:
    """Build morphological analysis dataset from corpus vocabulary.

    Selects diverse words from the vocabulary and analyzes them.

    Args:
        unigram_path: Path to unigram frequency Parquet
        output_path: Output path for morphology dataset
        num_words: Number of words to analyze
        min_frequency: Minimum word frequency

    Returns:
        DataFrame with morphological annotations
    """
    df = load_parquet(unigram_path)
    # Filter by minimum frequency
    df = df[df["frequency"] >= min_frequency]

    # Sample diverse words: mix of high, medium, low frequency
    if len(df) > num_words:
        high = df.head(num_words // 3)
        mid_start = len(df) // 3
        mid = df.iloc[mid_start : mid_start + num_words // 3]
        low = df.tail(num_words // 3)
        selected = pd.concat([high, mid, low]).drop_duplicates("token")
    else:
        selected = df

    words = selected["token"].tolist()[:num_words]
    log.info(f"Analyzing morphology for {len(words):,} words...")

    analyses = analyze_word_batch(words)

    result_df = pd.DataFrame(analyses)
    save_parquet(result_df, output_path)
    log.info(f"[green]✓[/green] Morphology dataset: {len(result_df):,} words → {output_path}")
    return result_df
