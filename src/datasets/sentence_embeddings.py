"""
A.8 — Sentence embeddings + FAISS indexing.

Computes sentence embeddings using LaBSE / multilingual-MPNet,
builds FAISS IVF-HNSW index for scalable retrieval.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.core.embeddings import batch_encode, build_faiss_index, save_faiss_index
from src.core.logger import get_logger
from src.core.storage import load_parquet, save_parquet

log = get_logger(__name__)


def compute_sentence_embeddings(
    corpus_path: str | Path,
    output_path: str | Path,
    model_name: str = "sentence-transformers/LaBSE",
    batch_size: int = 64,
    max_seq_length: int = 128,
    device: str = "cpu",
    sentence_column: str = "sentence",
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Compute sentence embeddings for the entire corpus.

    Args:
        corpus_path: Path to corpus Parquet
        output_path: Path to save embeddings (.npy)
        model_name: Sentence transformer model name
        batch_size: Encoding batch size
        max_seq_length: Maximum token length
        device: Device for inference

    Returns:
        Tuple of (embeddings array, corpus DataFrame)
    """
    from sentence_transformers import SentenceTransformer

    log.info(f"Loading sentence model: {model_name}")
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length

    df = load_parquet(corpus_path)
    sentences = df[sentence_column].tolist()

    log.info(f"Computing embeddings for {len(sentences):,} sentences...")
    embeddings = batch_encode(sentences, model, batch_size=batch_size)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, embeddings)
    log.info(f"[green]✓[/green] Saved embeddings: shape={embeddings.shape} → {output_path}")

    return embeddings, df


def build_sentence_index(
    embeddings_path: str | Path,
    index_path: str | Path,
    index_type: str = "IVF256,Flat",
    nprobe: int = 16,
) -> None:
    """Build and save FAISS index from sentence embeddings.

    Args:
        embeddings_path: Path to .npy embeddings
        index_path: Output path for FAISS index
        index_type: FAISS index factory string
        nprobe: Number of probe clusters
    """
    embeddings = np.load(embeddings_path).astype(np.float32)
    log.info(f"Building FAISS index from {embeddings.shape[0]:,} vectors (dim={embeddings.shape[1]})")

    index = build_faiss_index(embeddings, index_type=index_type, nprobe=nprobe)
    save_faiss_index(index, index_path)


def search_similar_sentences(
    query_texts: List[str],
    index_path: str | Path,
    corpus_path: str | Path,
    model_name: str = "sentence-transformers/LaBSE",
    top_k: int = 5,
    device: str = "cpu",
    sentence_column: str = "sentence",
) -> List[List[dict]]:
    """Search for similar sentences using FAISS index.

    Args:
        query_texts: Query sentences
        index_path: Path to FAISS index
        corpus_path: Path to corpus Parquet
        model_name: Same model used for indexing
        top_k: Number of results per query

    Returns:
        List of result lists, each with {sentence, score, index}
    """
    from sentence_transformers import SentenceTransformer

    from src.core.embeddings import load_faiss_index

    model = SentenceTransformer(model_name, device=device)
    index = load_faiss_index(index_path)
    df = load_parquet(corpus_path)

    # Encode queries
    query_embeddings = model.encode(
        query_texts, normalize_embeddings=True, convert_to_numpy=True
    ).astype(np.float32)

    # Search
    scores, indices = index.search(query_embeddings, top_k)

    results = []
    for q_idx in range(len(query_texts)):
        query_results = []
        for rank in range(top_k):
            doc_idx = indices[q_idx][rank]
            if doc_idx < len(df):
                query_results.append({
                    "sentence": df.iloc[doc_idx][sentence_column],
                    "score": float(scores[q_idx][rank]),
                    "index": int(doc_idx),
                })
        results.append(query_results)

    return results


def build_sentence_embeddings_pipeline(
    corpus_path: str | Path,
    output_dir: str | Path,
    model_name: str = "sentence-transformers/LaBSE",
    batch_size: int = 64,
    device: str = "cpu",
) -> dict:
    """Full sentence embedding + indexing pipeline.

    Returns:
        Dict with paths to embeddings and index files
    """
    output_dir = Path(output_dir)
    emb_path = output_dir / "sentence_embeddings.npy"
    idx_path = output_dir / "sentence_index.faiss"

    # Compute embeddings
    embeddings, df = compute_sentence_embeddings(
        corpus_path, emb_path, model_name=model_name,
        batch_size=batch_size, device=device,
    )

    # Build index
    build_sentence_index(emb_path, idx_path)

    return {
        "embeddings_path": str(emb_path),
        "index_path": str(idx_path),
        "num_sentences": len(df),
        "embedding_dim": embeddings.shape[1],
    }
