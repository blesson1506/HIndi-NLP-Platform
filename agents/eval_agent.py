"""
Evaluation Agent — runs benchmarks and generates reports.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from src.core.config import get_settings
from src.core.logger import get_logger

log = get_logger(__name__)


def run_evaluation_pipeline(state: Dict[str, Any]) -> Dict[str, Any]:
    """Run evaluation benchmarks on all trained models and corpus."""
    settings = get_settings()
    root = settings.project_root
    results = state.get("results", {})

    try:
        # Corpus statistics
        log.info("[bold blue]Computing corpus statistics...[/bold blue]")
        from src.evaluation.dashboard import corpus_statistics

        freq_dir = root / settings.paths.frequencies_dir
        stats = corpus_statistics(
            freq_dir / "unigrams.parquet",
            freq_dir / "bigrams.parquet" if (freq_dir / "bigrams.parquet").exists() else None,
            freq_dir / "trigrams.parquet" if (freq_dir / "trigrams.parquet").exists() else None,
        )
        results["corpus_stats"] = stats
        log.info(f"  Vocabulary: {stats['vocabulary_size']:,}")
        log.info(f"  Total tokens: {stats['total_tokens']:,}")

        # Readability sample
        log.info("[bold blue]Running readability analysis...[/bold blue]")
        from src.core.storage import load_parquet
        from src.evaluation.readability import compute_readability_metrics

        corpus = load_parquet(root / settings.paths.processed_dir / "corpus.parquet")
        sample = corpus.sample(min(100, len(corpus)))["sentence"]
        readability = [compute_readability_metrics(s) for s in sample]
        import numpy as np
        results["avg_sentence_length"] = float(np.mean([r["avg_sentence_length"] for r in readability]))
        results["avg_word_length"] = float(np.mean([r["avg_word_length"] for r in readability]))

        results["evaluation_pipeline"] = "completed"
        state["results"] = results
        log.info("[green bold]✓ Evaluation pipeline completed![/green bold]")

        # Print summary
        log.info("\n[bold]═══ Pipeline Summary ═══[/bold]")
        for key, value in results.items():
            if isinstance(value, dict):
                log.info(f"  {key}:")
                for k, v in value.items():
                    log.info(f"    {k}: {v}")
            else:
                log.info(f"  {key}: {value}")

    except Exception as e:
        log.error(f"Evaluation error: {e}")
        errors = state.get("errors", [])
        errors.append(f"evaluation: {str(e)}")
        state["errors"] = errors

    return state
