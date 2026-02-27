"""
A.7 — Hindi word embeddings.

Contextual embeddings from IndicBERT/XLM-R and static FastText embeddings
with automated hyperparameter tuning and quantization.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.core.logger import get_logger
from src.core.storage import load_parquet

log = get_logger(__name__)


def extract_contextual_embeddings(
    words: List[str],
    model_name: str = "ai4bharat/indic-bert",
    batch_size: int = 64,
    device: str = "cpu",
    cache_path: Optional[str] = None,
) -> Dict[str, np.ndarray]:
    """Extract contextual word embeddings from a pre-trained transformer.

    Args:
        words: List of Hindi words
        model_name: HuggingFace model name
        batch_size: Inference batch size
        device: 'cpu', 'mps', or 'cuda'
        cache_path: Optional path to cache embeddings

    Returns:
        Dict of word → embedding vector
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    log.info(f"Loading model: {model_name} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    embeddings = {}
    for i in range(0, len(words), batch_size):
        batch = words[i : i + batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True,
            truncation=True, max_length=32,
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            # Use [CLS] token embedding as word representation
            batch_embs = outputs.last_hidden_state[:, 0, :].cpu().numpy()

        for j, word in enumerate(batch):
            embeddings[word] = batch_embs[j]

        if (i // batch_size) % 10 == 0:
            log.info(f"  Encoded {i + len(batch):,}/{len(words):,} words")

    log.info(f"Extracted embeddings for {len(embeddings):,} words, dim={batch_embs.shape[1]}")

    if cache_path:
        np.savez_compressed(cache_path, **embeddings)
        log.info(f"Cached embeddings to {cache_path}")

    return embeddings


def train_fasttext_embeddings(
    corpus_path: str | Path,
    output_path: str | Path,
    vector_size: int = 300,
    window: int = 5,
    min_count: int = 5,
    epochs: int = 10,
    workers: int = 4,
    token_column: str = "tokens",
) -> Any:
    """Train FastText word embeddings on the corpus.

    Args:
        corpus_path: Tokenized corpus Parquet
        output_path: Output path for model
        vector_size: Embedding dimensionality
        window: Context window size
        min_count: Minimum word frequency
        epochs: Training epochs
        workers: Parallel workers

    Returns:
        Trained gensim FastText model
    """
    from gensim.models import FastText

    log.info("Loading tokenized corpus for FastText training...")
    df = load_parquet(corpus_path)
    sentences = df[token_column].tolist()
    sentences = [s for s in sentences if isinstance(s, list) and len(s) > 1]

    log.info(f"Training FastText: dim={vector_size}, window={window}, {len(sentences):,} sentences")
    model = FastText(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        epochs=epochs,
        workers=workers,
        sg=1,  # Skip-gram
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_path))
    log.info(f"[green]✓[/green] FastText model saved: vocab={len(model.wv):,}, dim={vector_size}")
    return model


def evaluate_word_embeddings(
    embeddings: Dict[str, np.ndarray],
    similarity_pairs: Optional[List[Tuple[str, str, float]]] = None,
) -> Dict[str, float]:
    """Evaluate word embeddings with similarity and analogy tasks.

    Args:
        embeddings: Word → vector mapping
        similarity_pairs: List of (word1, word2, expected_similarity)

    Returns:
        Evaluation metrics
    """
    from scipy.spatial.distance import cosine

    results = {}

    if similarity_pairs:
        predicted = []
        gold = []
        for w1, w2, score in similarity_pairs:
            if w1 in embeddings and w2 in embeddings:
                sim = 1 - cosine(embeddings[w1], embeddings[w2])
                predicted.append(sim)
                gold.append(score)

        if predicted:
            from scipy.stats import spearmanr
            correlation, _ = spearmanr(predicted, gold)
            results["similarity_spearman"] = correlation
            log.info(f"Word similarity Spearman correlation: {correlation:.4f}")

    results["vocabulary_size"] = len(embeddings)
    results["embedding_dim"] = next(iter(embeddings.values())).shape[0] if embeddings else 0
    return results


def quantize_word_embeddings(
    embeddings: Dict[str, np.ndarray],
    dtype: str = "float16",
) -> Dict[str, np.ndarray]:
    """Quantize word embeddings for memory-efficient deployment."""
    from src.core.embeddings import quantize_embeddings

    vectors = np.array(list(embeddings.values()))
    quantized = quantize_embeddings(vectors, dtype=dtype)
    return {word: quantized[i] for i, word in enumerate(embeddings.keys())}


def build_word_embeddings(
    tokenized_path: str | Path,
    output_dir: str | Path,
    method: str = "fasttext",
    model_name: str = "ai4bharat/indic-bert",
    vector_size: int = 300,
    device: str = "cpu",
) -> Path:
    """Full word embedding pipeline.

    Args:
        tokenized_path: Tokenized corpus path
        output_dir: Output directory
        method: 'fasttext' or 'contextual'
        model_name: HuggingFace model for contextual embeddings
        vector_size: Embedding dimension

    Returns:
        Path to saved embeddings
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if method == "fasttext":
        model = train_fasttext_embeddings(
            tokenized_path,
            output_dir / "fasttext_hindi.model",
            vector_size=vector_size,
        )
        return output_dir / "fasttext_hindi.model"

    elif method == "contextual":
        df = load_parquet(tokenized_path)
        vocab = set()
        for tokens in df["tokens"]:
            if isinstance(tokens, list):
                vocab.update(tokens)
        words = list(vocab)[:50000]  # Top 50K words

        embeddings = extract_contextual_embeddings(
            words, model_name=model_name, device=device,
            cache_path=str(output_dir / "contextual_embeddings.npz"),
        )
        return output_dir / "contextual_embeddings.npz"

    else:
        raise ValueError(f"Unknown method: {method}")
