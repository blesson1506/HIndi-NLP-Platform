"""
C.2 — RAG Pipeline: full orchestration (retrieve → rerank → generate).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from src.core.logger import get_logger

log = get_logger(__name__)


class RAGPipeline:
    """Full Retrieval-Augmented Generation pipeline for Hindi."""

    def __init__(
        self,
        index_path: str | Path,
        corpus_path: str | Path,
        model_name: str = "sentence-transformers/LaBSE",
        device: str = "cpu",
        rerank: bool = True,
    ):
        from src.tools.rag.retriever import HindiRetriever
        from src.tools.rag.generator import HindiGenerator

        self.retriever = HindiRetriever(index_path, corpus_path, model_name, device)
        self.generator = HindiGenerator()
        self.rerank = rerank
        log.info("RAG pipeline initialized")

    def query(
        self,
        question: str,
        retrieve_k: int = 20,
        rerank_k: int = 5,
        detect_hallucination: bool = False,
    ) -> Dict:
        """Process a query through the full RAG pipeline.

        1. Retrieve top-k candidates via FAISS
        2. Rerank using cross-encoder (optional)
        3. Generate response using LLM with context
        4. Check for hallucination (optional)
        """
        # Retrieve
        candidates = self.retriever.retrieve(question, top_k=retrieve_k)

        # Rerank
        if self.rerank and len(candidates) > rerank_k:
            context = self.retriever.rerank(question, candidates, top_k=rerank_k)
        else:
            context = candidates[:rerank_k]

        # Generate
        result = self.generator.generate(question, context)

        # Hallucination check
        if detect_hallucination:
            hallucination = self.generator.detect_hallucination(result["response"], context)
            result["hallucination_check"] = hallucination

        return result
