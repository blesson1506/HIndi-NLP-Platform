"""
C.2 — RAG Retriever: FAISS similarity search + cross-encoder reranking.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.core.logger import get_logger

log = get_logger(__name__)


class HindiRetriever:
    """FAISS-based retriever with optional cross-encoder reranking."""

    def __init__(
        self,
        index_path: str | Path,
        corpus_path: str | Path,
        model_name: str = "sentence-transformers/LaBSE",
        device: str = "cpu",
    ):
        from sentence_transformers import SentenceTransformer
        from src.core.embeddings import load_faiss_index
        from src.core.storage import load_parquet

        self.model = SentenceTransformer(model_name, device=device)
        self.index = load_faiss_index(index_path)
        self.corpus = load_parquet(corpus_path)
        log.info(f"Retriever loaded: {self.index.ntotal} indexed sentences")

    def retrieve(self, query: str, top_k: int = 10) -> List[Dict]:
        """Retrieve top-k similar sentences."""
        query_emb = self.model.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, indices = self.index.search(query_emb, top_k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.corpus):
                results.append({
                    "sentence": self.corpus.iloc[idx]["sentence"],
                    "score": float(score),
                    "index": int(idx),
                    "rank": rank + 1,
                })
        return results

    def rerank(self, query: str, candidates: List[Dict], top_k: int = 5) -> List[Dict]:
        """Rerank candidates using cross-encoder similarity."""
        try:
            from sentence_transformers import CrossEncoder
            reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            pairs = [(query, c["sentence"]) for c in candidates]
            scores = reranker.predict(pairs)
            for i, c in enumerate(candidates):
                c["rerank_score"] = float(scores[i])
            candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
            return candidates[:top_k]
        except Exception:
            return candidates[:top_k]
