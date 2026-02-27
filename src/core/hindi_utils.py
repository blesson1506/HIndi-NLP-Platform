"""
Hindi / Devanagari text utilities — detection, normalization, cleanup.
"""
from __future__ import annotations

import re
import unicodedata
from typing import List, Optional


# ─── Unicode Ranges ──────────────────────────────────────────────
DEVANAGARI_RANGE = range(0x0900, 0x097F + 1)
DEVANAGARI_EXT_RANGE = range(0x1CD0, 0x1CFF + 1)
VEDIC_EXT_RANGE = range(0xA8E0, 0xA8FF + 1)

# Compiled patterns
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_NON_DEVANAGARI_RE = re.compile(r"[^\u0900-\u097F\s\u0964\u0965।,.!?\-()\"\'0-9]")
_WIKI_MARKUP_RE = re.compile(
    r"\{\{[^}]*\}\}"       # templates
    r"|\[\[(?:File|Image|चित्र|फ़ाइल):[^\]]*\]\]"  # file links
    r"|\[\[[^\]]*\|"       # piped links prefix
    r"|\[\[|\]\]"          # remaining brackets
    r"|<ref[^>]*>.*?</ref>"  # references
    r"|<[^>]+>"            # HTML tags
    r"|\'{2,}"             # bold/italic markup
    r"|={2,}[^=]+=*"       # section headers
    r"|\*+\s*"             # bullet points
    r"|\|[^\n]*"           # table rows
    r"|\{\||\|\}"          # table delimiters
    , re.DOTALL
)
_URL_RE = re.compile(r"https?://\S+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_CATEGORY_RE = re.compile(r"\[\[(?:श्रेणी|Category):[^\]]*\]\]")


def is_devanagari(char: str) -> bool:
    """Check if a character is in the Devanagari Unicode block."""
    return ord(char) in DEVANAGARI_RANGE


def hindi_char_ratio(text: str) -> float:
    """Compute the ratio of Devanagari characters in text."""
    if not text:
        return 0.0
    total = len(text.replace(" ", ""))
    if total == 0:
        return 0.0
    hindi_count = len(_DEVANAGARI_RE.findall(text))
    return hindi_count / total


def is_hindi_text(text: str, threshold: float = 0.6) -> bool:
    """Check if text is predominantly Hindi (Devanagari script)."""
    return hindi_char_ratio(text) >= threshold


def normalize_unicode(text: str) -> str:
    """NFC normalize + fix common Devanagari encoding issues."""
    # NFC normalization
    text = unicodedata.normalize("NFC", text)
    # Remove zero-width characters except ZWNJ (used in Hindi)
    text = text.replace("\u200b", "")  # zero-width space
    text = text.replace("\u200d", "")  # zero-width joiner (rarely needed)
    text = text.replace("\ufeff", "")  # BOM
    # Normalize Devanagari nukta forms
    text = unicodedata.normalize("NFC", text)
    return text


def remove_wiki_markup(text: str) -> str:
    """Strip MediaWiki markup patterns from text."""
    text = _CATEGORY_RE.sub("", text)
    text = _URL_RE.sub("", text)
    text = _WIKI_MARKUP_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    return text.strip()


def clean_hindi_text(text: str) -> str:
    """Full cleaning pipeline for raw Hindi text."""
    text = normalize_unicode(text)
    text = remove_wiki_markup(text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    """Split Hindi text into sentences using purna viram (।) and standard punctuation."""
    # Split on purna viram, double danda, period, exclamation, question mark
    parts = re.split(r"[।॥.!?]+", text)
    sentences = []
    for part in parts:
        part = part.strip()
        if part and len(part) >= 5:
            sentences.append(part)
    return sentences


def is_valid_hindi_sentence(
    sentence: str,
    min_length: int = 5,
    max_length: int = 500,
    min_hindi_ratio: float = 0.6,
) -> bool:
    """Validate that a string is a proper Hindi sentence."""
    if not sentence:
        return False
    length = len(sentence)
    if length < min_length or length > max_length:
        return False
    if not is_hindi_text(sentence, threshold=min_hindi_ratio):
        return False
    # Must have at least 2 word-like tokens
    words = sentence.split()
    if len(words) < 2:
        return False
    return True
