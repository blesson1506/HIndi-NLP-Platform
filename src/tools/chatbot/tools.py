"""
C.1 — Hindi Chatbot Agent tools.

Custom LangChain tools for the chatbot: weather, news, translation, etc.
"""
from __future__ import annotations

from langchain_core.tools import tool


@tool
def search_hindi_corpus(query: str) -> str:
    """Search the Hindi corpus for relevant sentences matching the query."""
    try:
        from src.datasets.sentence_embeddings import search_similar_sentences
        from src.core.config import get_settings

        settings = get_settings()
        results = search_similar_sentences(
            [query],
            index_path=f"{settings.paths.faiss_dir}/sentence_index.faiss",
            corpus_path=f"{settings.paths.processed_dir}/corpus.parquet",
            top_k=3,
        )
        if results and results[0]:
            return "\n".join(r["sentence"] for r in results[0])
        return "कोई प्रासंगिक परिणाम नहीं मिला।"
    except Exception as e:
        return f"खोज में त्रुटि: {str(e)}"


@tool
def analyze_sentiment_tool(text: str) -> str:
    """Analyze the sentiment of Hindi text (positive/negative/neutral)."""
    try:
        from src.models.sentiment import predict_sentiment
        from src.core.config import get_settings

        settings = get_settings()
        result = predict_sentiment(text, f"{settings.paths.models_dir}/sentiment/best_model")
        return f"भावना: {result['sentiment']} (विश्वास: {result['confidence']:.2f})"
    except Exception:
        return "भावना विश्लेषण उपलब्ध नहीं है।"


@tool
def get_word_info(word: str) -> str:
    """Get morphological information about a Hindi word."""
    try:
        from src.datasets.morphology import analyze_word_morphology
        import json

        result = analyze_word_morphology(word)
        return json.dumps(result, ensure_ascii=False, indent=2)
    except Exception:
        return f"'{word}' के बारे में जानकारी उपलब्ध नहीं है।"


@tool
def transliterate_text(text: str) -> str:
    """Transliterate text between Hindi and Roman script."""
    from src.core.hindi_utils import is_hindi_text
    from src.datasets.transliteration import generate_transliteration_pairs

    direction = "hindi_to_roman" if is_hindi_text(text) else "roman_to_hindi"
    try:
        pairs = generate_transliteration_pairs([text], direction=direction)
        if pairs:
            key = "roman" if direction == "hindi_to_roman" else "hindi"
            return pairs[0].get(key, text)
    except Exception:
        pass
    return text


def get_chatbot_tools():
    """Return all available chatbot tools."""
    return [search_hindi_corpus, analyze_sentiment_tool, get_word_info, transliterate_text]
