"""
A.1 — MediaWiki XML → Hindi sentences (streaming parser).

Handles the 1.5GB hiwiki dump with memory-efficient iterparse,
stripping markup, splitting sentences, and emitting Parquet shards.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import pandas as pd

from src.core.hindi_utils import clean_hindi_text, is_valid_hindi_sentence, split_sentences
from src.core.logger import get_logger
from src.core.storage import save_parquet_shards

log = get_logger(__name__)

# Namespace in the MediaWiki export
_NS = "{http://www.mediawiki.org/xml/export-0.11/}"


def _extract_text_from_page(elem) -> Optional[Tuple[str, str]]:
    """Extract title and text content from a <page> element."""
    title_el = elem.find(f"{_NS}title")
    redirect_el = elem.find(f"{_NS}redirect")

    # Skip redirects
    if redirect_el is not None:
        return None

    title = title_el.text if title_el is not None else ""

    # Skip meta/project pages
    skip_prefixes = [
        "विकिपीडिया:", "सदस्य:", "सदस्य वार्ता:", "वार्ता:",
        "साँचा:", "श्रेणी:", "मीडियाविकि:", "सहायता:",
        "चित्र:", "MediaWiki:", "Wikipedia:", "User:",
        "Template:", "Category:", "Help:", "File:",
    ]
    if any(title.startswith(p) for p in skip_prefixes):
        return None

    revision = elem.find(f"{_NS}revision")
    if revision is None:
        return None
    text_el = revision.find(f"{_NS}text")
    if text_el is None or not text_el.text:
        return None

    return title, text_el.text


def iter_wiki_pages(
    xml_path: str | Path,
    sample_size: Optional[int] = None,
) -> Iterator[Tuple[str, str]]:
    """Streaming iterator over (title, text) from MediaWiki XML.

    Uses iterparse for constant-memory processing of the 1.5GB dump.

    Args:
        xml_path: Path to the wiki XML dump
        sample_size: If set, stop after this many pages (for dev runs)
    """
    xml_path = Path(xml_path)
    if not xml_path.exists():
        raise FileNotFoundError(f"Wiki dump not found: {xml_path}")

    log.info(f"Parsing wiki dump: [bold]{xml_path.name}[/bold] (sample={sample_size})")
    count = 0

    for event, elem in ET.iterparse(str(xml_path), events=("end",)):
        if elem.tag != f"{_NS}page":
            continue

        result = _extract_text_from_page(elem)
        elem.clear()  # Free memory

        if result is None:
            continue

        yield result
        count += 1

        if count % 10000 == 0:
            log.info(f"  Processed {count:,} pages...")

        if sample_size and count >= sample_size:
            log.info(f"  Reached sample limit ({sample_size})")
            break

    log.info(f"Total pages extracted: {count:,}")


def extract_sentences_from_wiki(
    xml_path: str | Path,
    output_dir: str | Path,
    shard_size: int = 50000,
    sample_size: Optional[int] = None,
    min_sentence_length: int = 5,
    max_sentence_length: int = 500,
    hindi_ratio: float = 0.6,
) -> List[Path]:
    """Full pipeline: Wiki XML → cleaned Hindi sentence Parquet shards.

    Args:
        xml_path: Path to wiki XML dump
        output_dir: Directory for output Parquet shards
        shard_size: Sentences per shard
        sample_size: Limit pages for dev
        min_sentence_length: Minimum sentence character count
        max_sentence_length: Maximum sentence character count
        hindi_ratio: Minimum Devanagari character ratio

    Returns:
        List of created Parquet shard paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_sentences = []
    all_sources = []
    shard_paths = []
    shard_idx = 0

    for title, text in iter_wiki_pages(xml_path, sample_size=sample_size):
        cleaned = clean_hindi_text(text)
        sentences = split_sentences(cleaned)

        for sent in sentences:
            sent = sent.strip()
            if is_valid_hindi_sentence(
                sent,
                min_length=min_sentence_length,
                max_length=max_sentence_length,
                min_hindi_ratio=hindi_ratio,
            ):
                all_sentences.append(sent)
                all_sources.append(title)

                # Flush shard when full
                if len(all_sentences) >= shard_size:
                    df = pd.DataFrame({
                        "sentence": all_sentences,
                        "source": all_sources,
                        "shard_id": shard_idx,
                    })
                    path = output_dir / f"raw_shard_{shard_idx:04d}.parquet"
                    from src.core.storage import save_parquet
                    save_parquet(df, path)
                    shard_paths.append(path)
                    shard_idx += 1
                    all_sentences.clear()
                    all_sources.clear()

    # Flush remaining
    if all_sentences:
        df = pd.DataFrame({
            "sentence": all_sentences,
            "source": all_sources,
            "shard_id": shard_idx,
        })
        path = output_dir / f"raw_shard_{shard_idx:04d}.parquet"
        from src.core.storage import save_parquet
        save_parquet(df, path)
        shard_paths.append(path)

    total = sum(len(pd.read_parquet(p)) for p in shard_paths)
    log.info(f"[green]✓[/green] Extracted {total:,} sentences in {len(shard_paths)} shards")
    return shard_paths
