#!/usr/bin/env python3
"""
Full pipeline runner — orchestrates corpus → training → evaluation.
"""
import sys
from pathlib import Path

import click

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.config import load_settings
from src.core.logger import setup_root_logger, get_logger

log = get_logger(__name__)


@click.command()
@click.option("--config", default="config/settings.yaml", help="Settings YAML path")
@click.option("--sample-size", default=None, type=int, help="Limit wiki pages for dev")
@click.option("--skip-training", is_flag=True, help="Skip model training")
def main(config: str, sample_size: int, skip_training: bool):
    """Run the full Hindi NLP pipeline."""
    setup_root_logger()
    settings = load_settings(settings_path=config)
    log.info("[bold]═══ Hindi NLP Platform — Full Pipeline ═══[/bold]")

    from agents.corpus_agent import run_corpus_pipeline
    from agents.training_agent import run_training_pipeline
    from agents.eval_agent import run_evaluation_pipeline

    state = {"config": {"sample_size": sample_size}, "results": {}, "errors": []}

    # Corpus
    state = run_corpus_pipeline(state)

    # Training
    if not skip_training:
        state = run_training_pipeline(state)

    # Evaluation
    state = run_evaluation_pipeline(state)

    # Summary
    if state.get("errors"):
        log.warning(f"Pipeline completed with {len(state['errors'])} errors:")
        for e in state["errors"]:
            log.warning(f"  ⚠ {e}")
    else:
        log.info("[green bold]✓ Full pipeline completed successfully![/green bold]")


if __name__ == "__main__":
    main()
