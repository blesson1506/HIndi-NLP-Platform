"""Tests for Hindi text utilities."""
import pytest
from src.core.hindi_utils import (
    is_devanagari, is_hindi_text, hindi_char_ratio,
    normalize_unicode, remove_wiki_markup, clean_hindi_text,
    split_sentences, is_valid_hindi_sentence,
)


class TestDevanagariDetection:
    def test_devanagari_char(self):
        assert is_devanagari("अ")
        assert is_devanagari("क")
        assert not is_devanagari("a")
        assert not is_devanagari("1")

    def test_hindi_text(self):
        assert is_hindi_text("यह एक हिंदी वाक्य है")
        assert not is_hindi_text("This is an English sentence")

    def test_hindi_ratio(self):
        ratio = hindi_char_ratio("यह test है")
        assert 0.3 < ratio < 0.8

    def test_empty_text(self):
        assert hindi_char_ratio("") == 0.0
        assert not is_hindi_text("")


class TestNormalization:
    def test_basic_normalize(self):
        text = "हिन्दी\u200bभाषा"  # with zero-width space
        result = normalize_unicode(text)
        assert "\u200b" not in result

    def test_bom_removal(self):
        text = "\ufeffहिंदी"
        result = normalize_unicode(text)
        assert not result.startswith("\ufeff")


class TestWikiMarkup:
    def test_template_removal(self):
        text = "कुछ {{template}} टेक्स्ट"
        result = remove_wiki_markup(text)
        assert "{{" not in result

    def test_url_removal(self):
        text = "देखें https://example.com यहाँ"
        result = remove_wiki_markup(text)
        assert "https" not in result

    def test_category_removal(self):
        text = "टेक्स्ट [[श्रेणी:विज्ञान]] और"
        result = remove_wiki_markup(text)
        assert "श्रेणी" not in result


class TestSentenceSplitting:
    def test_purna_viram(self):
        text = "यह पहला वाक्य है। यह दूसरा वाक्य है।"
        sentences = split_sentences(text)
        assert len(sentences) == 2

    def test_devanagari_danda(self):
        text = "पहला वाक्य। दूसरा वाक्य"
        sentences = split_sentences(text)
        assert len(sentences) >= 1

    def test_min_length_filter(self):
        text = "हाँ। यह एक लंबा और सही वाक्य है।"
        sentences = split_sentences(text)
        # "हाँ" is too short (3 chars, less than 5)
        for s in sentences:
            assert len(s) >= 5


class TestSentenceValidation:
    def test_valid_sentence(self):
        assert is_valid_hindi_sentence("यह एक अच्छा हिंदी वाक्य है")

    def test_too_short(self):
        assert not is_valid_hindi_sentence("हाँ")

    def test_non_hindi(self):
        assert not is_valid_hindi_sentence("This is English only")

    def test_single_word(self):
        assert not is_valid_hindi_sentence("शब्द")
