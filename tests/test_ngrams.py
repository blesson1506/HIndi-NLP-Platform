"""Tests for n-gram frequency computation."""
import pytest
import pandas as pd
from collections import Counter
from src.datasets.ngrams import count_ngrams, ngrams_to_dataframe, compute_pmi


class TestNgramCounting:
    def test_unigrams(self):
        series = pd.Series([["यह", "एक", "वाक्य", "है"], ["यह", "दूसरा", "वाक्य", "है"]])
        counter = count_ngrams(series, n=1, min_frequency=1)
        assert counter[("यह",)] == 2
        assert counter[("है",)] == 2
        assert counter[("एक",)] == 1

    def test_bigrams(self):
        series = pd.Series([["यह", "एक", "वाक्य"]])
        counter = count_ngrams(series, n=2, min_frequency=1)
        assert counter[("यह", "एक")] == 1
        assert counter[("एक", "वाक्य")] == 1

    def test_trigrams(self):
        series = pd.Series([["यह", "एक", "अच्छा", "वाक्य"]])
        counter = count_ngrams(series, n=3, min_frequency=1)
        assert counter[("यह", "एक", "अच्छा")] == 1

    def test_min_frequency_pruning(self):
        series = pd.Series([["यह", "वाक्य"], ["यह", "दूसरा"]])
        counter = count_ngrams(series, n=1, min_frequency=2)
        assert ("यह",) in counter
        assert ("वाक्य",) not in counter

    def test_empty_series(self):
        series = pd.Series([])
        counter = count_ngrams(series, n=1)
        assert len(counter) == 0


class TestNgramDataframe:
    def test_unigram_df(self):
        counter = Counter({("यह",): 10, ("है",): 8, ("वाक्य",): 3})
        df = ngrams_to_dataframe(counter, n=1)
        assert "token" in df.columns
        assert "frequency" in df.columns
        assert "rank" in df.columns
        assert df.iloc[0]["frequency"] >= df.iloc[-1]["frequency"]

    def test_bigram_df(self):
        counter = Counter({("यह", "है"): 5})
        df = ngrams_to_dataframe(counter, n=2)
        assert "bigram" in df.columns


class TestPMI:
    def test_basic_pmi(self):
        bigrams = Counter({("अच्छा", "दिन"): 10})
        unigrams = Counter({("अच्छा",): 20, ("दिन",): 30})
        pmi = compute_pmi(bigrams, unigrams, total_tokens=100)
        assert ("अच्छा", "दिन") in pmi
        assert isinstance(pmi[("अच्छा", "दिन")], float)
