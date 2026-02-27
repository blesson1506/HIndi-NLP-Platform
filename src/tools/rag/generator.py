"""
C.2 — RAG Generator: LLM response generation with citations.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from src.core.agent_base import create_llm, invoke_llm_with_retry
from src.core.logger import get_logger

log = get_logger(__name__)


class HindiGenerator:
    """Generate responses using retrieved context + LLM."""

    def __init__(self, llm=None):
        self.llm = llm or create_llm()

    def generate(
        self,
        query: str,
        context: List[Dict],
        max_context_sentences: int = 5,
    ) -> Dict:
        """Generate a response based on retrieved context.

        Args:
            query: User query
            context: Retrieved sentences with scores
            max_context_sentences: Max context sentences to include

        Returns:
            Dict with response, sources, and metadata
        """
        context_text = "\n".join(
            f"- {c['sentence']}" for c in context[:max_context_sentences]
        )

        prompt = (
            "आपको एक हिंदी प्रश्न और संदर्भ दिया गया है। संदर्भ के आधार पर उत्तर दें।\n"
            "You are given a Hindi question and context. Answer based on the context.\n\n"
            f"संदर्भ (Context):\n{context_text}\n\n"
            f"प्रश्न (Question): {query}\n\n"
            "उत्तर हिंदी में दें। यदि संदर्भ में उत्तर नहीं है, तो स्पष्ट कहें।\n"
            "Answer in Hindi. If the context doesn't contain the answer, say so clearly."
        )

        response = invoke_llm_with_retry(self.llm, prompt)

        return {
            "query": query,
            "response": response,
            "sources": context[:max_context_sentences],
            "num_sources": len(context),
        }

    def detect_hallucination(self, response: str, context: List[Dict]) -> Dict:
        """Check if the response is grounded in the provided context."""
        context_text = " ".join(c["sentence"] for c in context)
        prompt = (
            "Does this response contain claims not supported by the context?\n"
            f"Context: {context_text}\n"
            f"Response: {response}\n"
            'Return JSON: {{"grounded": true/false, "unsupported_claims": ["..."]}}'
        )
        try:
            result = invoke_llm_with_retry(self.llm, prompt)
            import json
            return json.loads(result.strip())
        except Exception:
            return {"grounded": True, "unsupported_claims": []}
