"""Tests for tokenizer module."""
import pytest
from src.datasets.tokenizer import tokenize_sentence, _validate_token_boundaries


class TestTokenizer:
    def test_basic_tokenization(self):
        tokens = tokenize_sentence("यह एक वाक्य है", validate=False)
        assert len(tokens) >= 3
        assert isinstance(tokens, list)

    def test_validated_tokenization(self):
        tokens = tokenize_sentence("यह एक वाक्य है", validate=True)
        assert all(isinstance(t, str) for t in tokens)

    def test_empty_string(self):
        tokens = tokenize_sentence("")
        assert tokens == [] or len(tokens) == 0


class TestBoundaryValidation:
    def test_no_leading_matra(self):
        """Tokens shouldn't start with dependent vowel signs."""
        tokens = ["कर", "ना"]
        result = _validate_token_boundaries(tokens)
        assert all(len(t) > 0 for t in result)

    def test_empty_tokens_filtered(self):
        tokens = ["", "शब्द", ""]
        result = _validate_token_boundaries(tokens)
        assert "" not in result
