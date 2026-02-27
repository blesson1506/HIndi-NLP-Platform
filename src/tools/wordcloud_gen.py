"""
C.7 — Hindi Word Cloud Generator.

Generates word clouds from Hindi text with configurable stop word filtering.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wordcloud import WordCloud

from src.core.logger import get_logger
from src.core.storage import load_parquet
from src.datasets.stopwords import BASE_STOPWORDS

log = get_logger(__name__)


def generate_wordcloud(
    text: Optional[str] = None,
    frequencies: Optional[Dict[str, int]] = None,
    stopwords: Optional[Set[str]] = None,
    output_path: str = "wordcloud.png",
    width: int = 1200,
    height: int = 600,
    background_color: str = "white",
    colormap: str = "viridis",
    font_path: Optional[str] = None,
    max_words: int = 200,
) -> str:
    """Generate a Hindi word cloud.

    Args:
        text: Raw Hindi text (used if frequencies not provided)
        frequencies: Pre-computed word frequencies
        stopwords: Stop words to exclude
        output_path: Path to save the image
        width: Image width in pixels
        height: Image height in pixels
        background_color: Background color
        colormap: Matplotlib colormap name
        font_path: Path to Hindi-supporting font
        max_words: Maximum number of words

    Returns:
        Path to generated image
    """
    stopwords = stopwords or BASE_STOPWORDS

    wc = WordCloud(
        width=width,
        height=height,
        background_color=background_color,
        colormap=colormap,
        max_words=max_words,
        font_path=font_path,
        stopwords=stopwords,
        regexp=r"[\u0900-\u097F]+",  # Match Devanagari words
    )

    if frequencies:
        # Filter stopwords from frequencies
        filtered = {k: v for k, v in frequencies.items() if k not in stopwords}
        wc.generate_from_frequencies(filtered)
    elif text:
        wc.generate(text)
    else:
        raise ValueError("Either 'text' or 'frequencies' must be provided")

    fig, ax = plt.subplots(1, 1, figsize=(width / 100, height / 100))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.savefig(output_path, dpi=100, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)

    log.info(f"[green]✓[/green] Word cloud saved to {output_path}")
    return output_path


def wordcloud_from_corpus(
    unigram_path: str | Path,
    output_path: str = "wordcloud.png",
    stopword_path: Optional[str | Path] = None,
    max_words: int = 200,
) -> str:
    """Generate word cloud from corpus unigram frequencies.

    Args:
        unigram_path: Path to unigram frequency Parquet
        output_path: Output image path
        stopword_path: Optional stop word Parquet
        max_words: Maximum words in cloud
    """
    df = load_parquet(unigram_path)
    frequencies = dict(zip(df["token"], df["frequency"]))

    stopwords = BASE_STOPWORDS.copy()
    if stopword_path:
        sw_df = load_parquet(stopword_path)
        stopwords.update(sw_df["word"].tolist())

    return generate_wordcloud(
        frequencies=frequencies,
        stopwords=stopwords,
        output_path=output_path,
        max_words=max_words,
    )
