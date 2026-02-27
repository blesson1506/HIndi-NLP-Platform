"""
D.2 — Hindi Corpus Statistics Dashboard (Plotly + Streamlit).

Interactive corpus analytics: token counts, vocabulary growth, entropy,
n-gram distributions, and natural language querying.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.core.logger import get_logger
from src.core.storage import load_parquet

log = get_logger(__name__)


def corpus_statistics(
    unigram_path: str | Path,
    bigram_path: Optional[str | Path] = None,
    trigram_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Compute corpus statistics from frequency data."""
    uni = load_parquet(unigram_path)
    stats = {
        "vocabulary_size": len(uni),
        "total_tokens": int(uni["frequency"].sum()),
        "hapax_legomena": int((uni["frequency"] == 1).sum()),
        "top_10_words": uni.head(10)[["token", "frequency"]].to_dict("records"),
        "mean_frequency": float(uni["frequency"].mean()),
        "median_frequency": float(uni["frequency"].median()),
    }

    if bigram_path:
        bi = load_parquet(bigram_path)
        stats["num_bigrams"] = len(bi)
        if "pmi" in bi.columns:
            stats["mean_pmi"] = float(bi["pmi"].mean())

    if trigram_path:
        tri = load_parquet(trigram_path)
        stats["num_trigrams"] = len(tri)

    return stats


def run_dashboard():
    """Launch the corpus statistics Streamlit dashboard."""
    st.set_page_config(page_title="Hindi Corpus Dashboard", page_icon="📊", layout="wide")
    st.title("📊 Hindi Corpus Statistics Dashboard")

    # Data paths
    data_dir = Path("data/frequencies")
    uni_path = data_dir / "unigrams.parquet"
    bi_path = data_dir / "bigrams.parquet"
    tri_path = data_dir / "trigrams.parquet"

    if not uni_path.exists():
        st.error("No frequency data found. Run the corpus pipeline first: `make corpus`")
        return

    uni = load_parquet(uni_path)

    # ─── Overview ────────────────────────────────────────────────
    st.header("📈 Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Vocabulary Size", f"{len(uni):,}")
    col2.metric("Total Tokens", f"{int(uni['frequency'].sum()):,}")
    col3.metric("Hapax Legomena", f"{int((uni['frequency'] == 1).sum()):,}")
    col4.metric("Mean Frequency", f"{uni['frequency'].mean():.1f}")

    # ─── Zipf Distribution ──────────────────────────────────────
    st.header("📉 Zipf Distribution")
    if "log_rank" in uni.columns and "log_frequency" in uni.columns:
        fig = px.scatter(
            uni.head(5000), x="log_rank", y="log_frequency",
            title="Zipf's Law: Log Rank vs Log Frequency",
            labels={"log_rank": "Log₁₀(Rank)", "log_frequency": "Log₁₀(Frequency)"},
            opacity=0.5,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ─── Top Words ───────────────────────────────────────────────
    st.header("🔤 Top Words")
    n_top = st.slider("Show top N words", 10, 100, 30)
    fig = px.bar(
        uni.head(n_top), x="token", y="frequency",
        title=f"Top {n_top} Most Frequent Words",
        labels={"token": "Word", "frequency": "Frequency"},
    )
    fig.update_xaxes(tickangle=45)
    st.plotly_chart(fig, use_container_width=True)

    # ─── Frequency Distribution ──────────────────────────────────
    st.header("📊 Frequency Distribution")
    fig = px.histogram(
        uni[uni["frequency"] <= 100], x="frequency", nbins=50,
        title="Word Frequency Distribution (freq ≤ 100)",
        labels={"frequency": "Frequency", "count": "Number of Words"},
    )
    st.plotly_chart(fig, use_container_width=True)

    # ─── Bigrams ─────────────────────────────────────────────────
    if bi_path.exists():
        st.header("🔗 Top Bigrams")
        bi = load_parquet(bi_path)
        fig = px.bar(
            bi.head(20), x="bigram", y="frequency",
            title="Top 20 Bigrams",
            color="pmi" if "pmi" in bi.columns else None,
        )
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)

    # ─── Trigrams ────────────────────────────────────────────────
    if tri_path.exists():
        st.header("🔗 Top Trigrams")
        tri = load_parquet(tri_path)
        fig = px.bar(
            tri.head(15), x="trigram", y="frequency",
            title="Top 15 Trigrams",
        )
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)

    # ─── Search ──────────────────────────────────────────────────
    st.header("🔍 Word Search")
    search = st.text_input("Search for a word:")
    if search:
        matches = uni[uni["token"].str.contains(search, na=False)]
        if len(matches) > 0:
            st.dataframe(matches.head(20))
        else:
            st.info("No matches found.")


if __name__ == "__main__":
    run_dashboard()
