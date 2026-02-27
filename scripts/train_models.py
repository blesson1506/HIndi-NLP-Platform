#!/usr/bin/env python3
"""
Model training pipeline — POS, NER, sentiment, text classification, language ID.
"""
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.config import load_settings
from src.core.logger import setup_root_logger, get_logger

log = get_logger(__name__)


@click.command()
@click.option("--config", default="config/settings.yaml", help="Settings YAML path")
@click.option("--models", default="all", help="Comma-separated model names or 'all'")
def main(config: str, models: str):
    """Train supervised models."""
    setup_root_logger()
    settings = load_settings(settings_path=config)
    log.info("[bold]═══ Hindi Model Training ═══[/bold]")

    from agents.training_agent import run_training_pipeline

    state = {"config": {"models": models}, "results": {}, "errors": []}
    state = run_training_pipeline(state)

    results = state.get("results", {})
    log.info(f"\n[bold]Training Results:[/bold]")
    for k, v in results.items():
        log.info(f"  {k}: {v}")


if __name__ == "__main__":
    main()
