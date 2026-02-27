"""
Corpus Building Agent — manages the end-to-end data pipeline.

parse → clean → dedup → tokenize → n-grams → stopwords → embeddings
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from src.core.config import get_settings
from src.core.logger import get_logger

log = get_logger(__name__)


def run_corpus_pipeline(state: Dict[str, Any]) -> Dict[str, Any]:
    """Execute the full corpus building pipeline."""
    settings = get_settings()
    root = settings.project_root
    results = state.get("results", {})

    try:
        # Step 1: Parse Wiki XML → raw sentences
        log.info("[bold blue]Stage 1: Parsing Wiki dump...[/bold blue]")
        from src.datasets.wiki_parser import extract_sentences_from_wiki

        sample_size = state.get("config", {}).get("sample_size", None)
        raw_shards = extract_sentences_from_wiki(
            root / settings.paths.wiki_dump,
            root / settings.paths.raw_dir,
            sample_size=sample_size,
            shard_size=settings.processing.get("wiki_parser", {}).get("shard_size", 50000),
        )
        results["raw_shards"] = len(raw_shards)

        # Step 2: Build corpus (rule-based cleaning + dedup — fully offline)
        log.info("[bold blue]Stage 2: Building corpus...[/bold blue]")
        from src.datasets.corpus_builder import build_corpus

        corpus_path = root / settings.paths.processed_dir / "corpus.parquet"
        corpus_df = build_corpus(
            root / settings.paths.raw_dir,
            corpus_path,
            deduplicate=True,
        )
        results["corpus_size"] = len(corpus_df)

        # Step 3: Tokenize
        log.info("[bold blue]Stage 3: Tokenizing corpus...[/bold blue]")
        from src.datasets.tokenizer import tokenize_corpus

        tokenized_path = root / settings.paths.tokenized_dir / "tokenized.parquet"
        tok_cfg = settings.processing.get("tokenizer", {})
        tokenize_corpus(
            corpus_path, tokenized_path,
            batch_size=tok_cfg.get("batch_size", 10000),
            max_workers=tok_cfg.get("max_workers", 4),
        )

        # Step 4: N-gram frequencies
        log.info("[bold blue]Stage 4: Computing n-gram frequencies...[/bold blue]")
        from src.datasets.ngrams import build_ngram_frequencies

        ngram_cfg = settings.processing.get("ngrams", {})
        ngrams = build_ngram_frequencies(
            tokenized_path,
            root / settings.paths.frequencies_dir,
            min_frequency=ngram_cfg.get("min_frequency", 2),
            pmi_threshold=ngram_cfg.get("pmi_threshold", 2.0),
        )
        results["vocabulary_size"] = len(ngrams["unigrams"])
        results["num_bigrams"] = len(ngrams["bigrams"])
        results["num_trigrams"] = len(ngrams["trigrams"])

        # Step 5: Stop words
        log.info("[bold blue]Stage 5: Building stop word list...[/bold blue]")
        from src.datasets.stopwords import build_stopwords

        build_stopwords(
            root / settings.paths.frequencies_dir / "unigrams.parquet",
            tokenized_path,
            root / settings.paths.frequencies_dir / "stopwords.parquet",
            use_llm=False,
        )

        results["corpus_pipeline"] = "completed"
        state["results"] = results
        log.info("[green bold]✓ Corpus pipeline completed![/green bold]")

    except Exception as e:
        log.error(f"Corpus pipeline error: {e}")
        errors = state.get("errors", [])
        errors.append(f"corpus: {str(e)}")
        state["errors"] = errors

    return state
