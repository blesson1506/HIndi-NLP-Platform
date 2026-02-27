"""
Training Agent — manages model labeling, training, and evaluation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from src.core.config import get_settings
from src.core.logger import get_logger

log = get_logger(__name__)


def run_training_pipeline(state: Dict[str, Any]) -> Dict[str, Any]:
    """Execute the model training pipeline."""
    settings = get_settings()
    root = settings.project_root
    results = state.get("results", {})
    corpus_path = root / settings.paths.processed_dir / "corpus.parquet"

    try:
        models_dir = root / settings.paths.models_dir

        # POS Tagger
        log.info("[bold blue]Training POS Tagger...[/bold blue]")
        from src.models.pos_tagger import generate_silver_labels, train_pos_model

        pos_labels = models_dir / "pos_tagger" / "silver_labels.parquet"
        pos_labels.parent.mkdir(parents=True, exist_ok=True)
        generate_silver_labels(corpus_path, pos_labels, sample_size=1000)
        pos_cfg = settings.models.get("pos_tagger", {})
        train_pos_model(
            pos_labels, models_dir / "pos_tagger",
            base_model=pos_cfg.get("base_model", "xlm-roberta-base"),
            epochs=pos_cfg.get("epochs", 5),
        )
        results["pos_tagger"] = "trained"

        # NER
        log.info("[bold blue]Training NER Model...[/bold blue]")
        from src.models.ner_model import generate_ner_silver_labels, train_ner_model

        ner_labels = models_dir / "ner" / "silver_labels.parquet"
        ner_labels.parent.mkdir(parents=True, exist_ok=True)
        generate_ner_silver_labels(corpus_path, ner_labels, sample_size=1000)
        train_ner_model(ner_labels, models_dir / "ner")
        results["ner_model"] = "trained"

        # Sentiment
        log.info("[bold blue]Training Sentiment Classifier...[/bold blue]")
        from src.models.sentiment import generate_sentiment_data, train_sentiment_model

        sentiment_data = models_dir / "sentiment" / "data.parquet"
        sentiment_data.parent.mkdir(parents=True, exist_ok=True)
        from src.core.storage import save_parquet
        sent_df = generate_sentiment_data(count_per_class=200)
        save_parquet(sent_df, sentiment_data)
        train_sentiment_model(sentiment_data, models_dir / "sentiment")
        results["sentiment_model"] = "trained"

        # Language Identifier
        log.info("[bold blue]Training Language Identifier...[/bold blue]")
        from src.models.lang_identifier import generate_code_mixed_data, train_language_identifier

        lang_data = models_dir / "lang_id" / "data.parquet"
        lang_data.parent.mkdir(parents=True, exist_ok=True)
        lang_df = generate_code_mixed_data(count=500)
        save_parquet(lang_df, lang_data)
        train_language_identifier(lang_data, models_dir / "lang_id")
        results["lang_identifier"] = "trained"

        results["training_pipeline"] = "completed"
        state["results"] = results
        log.info("[green bold]✓ Training pipeline completed![/green bold]")

    except Exception as e:
        log.error(f"Training pipeline error: {e}")
        errors = state.get("errors", [])
        errors.append(f"training: {str(e)}")
        state["errors"] = errors

    return state
