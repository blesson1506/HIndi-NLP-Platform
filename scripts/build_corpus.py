#!/usr/bin/env python3
"""
Corpus building pipeline — Wiki XML → cleaned, tokenized, n-gram data.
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
@click.option("--sample-size", default=None, type=int, help="Limit wiki pages (for dev)")
@click.option("--output", default="data", help="Output base directory")
def main(config: str, sample_size: int, output: str):
    """Build the Hindi corpus from Wikipedia dump."""
    setup_root_logger()
    settings = load_settings(settings_path=config)
    log.info("[bold]═══ Hindi Corpus Builder ═══[/bold]")

    from agents.corpus_agent import run_corpus_pipeline

    state = {"config": {"sample_size": sample_size}, "results": {}, "errors": []}
    state = run_corpus_pipeline(state)

    results = state.get("results", {})
    log.info(f"\n[bold]Results:[/bold]")
    for k, v in results.items():
        log.info(f"  {k}: {v}")


if __name__ == "__main__":
    main()
