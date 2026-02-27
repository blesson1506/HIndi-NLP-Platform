"""
Embedding utilities — batch computation, caching, quantization.
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from src.core.logger import get_logger

log = get_logger(__name__)


class EmbeddingCache:
    """Disk-backed embedding cache to avoid recomputation."""

    def __init__(self, cache_dir: Union[str, Path]):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.cache_dir / "cache_index.pkl"
        self._index: Dict[str, str] = self._load_index()

    def _load_index(self) -> Dict[str, str]:
        if self._index_path.exists():
            with open(self._index_path, "rb") as f:
                return pickle.load(f)
        return {}

    def _save_index(self):
        with open(self._index_path, "wb") as f:
            pickle.dump(self._index, f)

    def get(self, key: str) -> Optional[np.ndarray]:
        if key in self._index:
            path = self.cache_dir / self._index[key]
            if path.exists():
                return np.load(path)
        return None

    def put(self, key: str, embedding: np.ndarray):
        filename = f"emb_{len(self._index):08d}.npy"
        np.save(self.cache_dir / filename, embedding)
        self._index[key] = filename
        if len(self._index) % 1000 == 0:
            self._save_index()

    def flush(self):
        self._save_index()


def batch_encode(
    texts: List[str],
    model,
    batch_size: int = 64,
    show_progress: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """Batch encode texts using a sentence-transformer model.

    Args:
        texts: Input text list
        model: SentenceTransformer model instance
        batch_size: Encoding batch size
        show_progress: Show progress bar
        normalize: L2-normalize embeddings
    """
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=normalize,
        convert_to_numpy=True,
    )
    log.info(f"Encoded {len(texts):,} texts → shape {embeddings.shape}")
    return embeddings


def quantize_embeddings(
    embeddings: np.ndarray,
    dtype: str = "float16",
) -> np.ndarray:
    """Quantize embeddings for memory-efficient storage.

    Args:
        embeddings: Full-precision embeddings
        dtype: Target dtype ('float16' or 'int8')
    """
    if dtype == "float16":
        return embeddings.astype(np.float16)
    elif dtype == "int8":
        # Scale to int8 range
        max_val = np.abs(embeddings).max(axis=1, keepdims=True)
        max_val = np.where(max_val == 0, 1, max_val)
        scaled = (embeddings / max_val * 127).astype(np.int8)
        return scaled
    return embeddings


def build_faiss_index(
    embeddings: np.ndarray,
    index_type: str = "IVF256,Flat",
    nprobe: int = 16,
):
    """Build a FAISS index for fast similarity search.

    Args:
        embeddings: Normalized embeddings (float32)
        index_type: FAISS index factory string
        nprobe: Number of probes for IVF indices
    """
    import faiss

    d = embeddings.shape[1]
    embeddings = embeddings.astype(np.float32)

    if embeddings.shape[0] < 1000:
        # Too few vectors for IVF, use flat index
        index = faiss.IndexFlatIP(d)
    else:
        index = faiss.index_factory(d, index_type, faiss.METRIC_INNER_PRODUCT)
        if hasattr(index, "nprobe"):
            index.nprobe = nprobe
        # Train the index
        log.info(f"Training FAISS index ({index_type}) on {len(embeddings):,} vectors...")
        index.train(embeddings)

    index.add(embeddings)
    log.info(f"FAISS index built: {index.ntotal:,} vectors, dim={d}")
    return index


def save_faiss_index(index, path: Union[str, Path]):
    """Save FAISS index to disk."""
    import faiss

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))
    log.info(f"Saved FAISS index to [bold]{path}[/bold]")


def load_faiss_index(path: Union[str, Path]):
    """Load FAISS index from disk."""
    import faiss

    path = Path(path)
    index = faiss.read_index(str(path))
    log.info(f"Loaded FAISS index: {index.ntotal:,} vectors")
    return index
