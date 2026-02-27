"""
Configuration loader — merges settings.yaml + .env into typed Settings.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv


def _resolve_env_vars(value: str) -> str:
    """Resolve ${VAR:default} patterns in YAML string values."""
    import re

    def _replace(match):
        var_name = match.group(1)
        default = match.group(3) if match.group(3) is not None else ""
        return os.environ.get(var_name, default)

    return re.sub(r"\$\{(\w+)(:([^}]*))?\}", _replace, value)


def _deep_resolve(obj: Any) -> Any:
    """Recursively resolve env vars in a nested dict/list."""
    if isinstance(obj, str):
        return _resolve_env_vars(obj)
    if isinstance(obj, dict):
        return {k: _deep_resolve(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_resolve(v) for v in obj]
    return obj


@dataclass
class PathSettings:
    wiki_dump: str = "hiwiki-20260201-pages-articles-multistream.xml"
    data_dir: str = "data"
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    tokenized_dir: str = "data/tokenized"
    frequencies_dir: str = "data/frequencies"
    embeddings_dir: str = "data/embeddings"
    models_dir: str = "data/models"
    faiss_dir: str = "data/faiss_index"
    transliteration_dir: str = "data/transliteration"

    def ensure_dirs(self, base: Path) -> None:
        """Create all data directories."""
        for attr in vars(self):
            val = getattr(self, attr)
            if attr.endswith("_dir"):
                (base / val).mkdir(parents=True, exist_ok=True)


@dataclass
class Settings:
    """Global settings loaded from YAML + env."""

    paths: PathSettings = field(default_factory=PathSettings)
    processing: Dict[str, Any] = field(default_factory=dict)
    models: Dict[str, Any] = field(default_factory=dict)
    api: Dict[str, Any] = field(default_factory=dict)
    dashboard: Dict[str, Any] = field(default_factory=dict)

    # LLM settings (from agents.yaml)
    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.0-flash"
    llm_temperature: float = 0.3
    llm_max_tokens: int = 4096

    # Runtime
    project_root: Path = field(default_factory=lambda: Path.cwd())


def load_settings(
    settings_path: Optional[str] = None,
    agents_path: Optional[str] = None,
    env_path: Optional[str] = None,
    project_root: Optional[Path] = None,
) -> Settings:
    """Load and merge configuration from YAML files and environment."""
    root = project_root or Path.cwd()

    # Load .env
    env_file = root / (env_path or ".env")
    if env_file.exists():
        load_dotenv(env_file)

    # Load settings.yaml
    settings_file = root / (settings_path or "config/settings.yaml")
    raw_settings: Dict[str, Any] = {}
    if settings_file.exists():
        with open(settings_file) as f:
            raw_settings = _deep_resolve(yaml.safe_load(f) or {})

    # Load agents.yaml
    agents_file = root / (agents_path or "config/agents.yaml")
    raw_agents: Dict[str, Any] = {}
    if agents_file.exists():
        with open(agents_file) as f:
            raw_agents = _deep_resolve(yaml.safe_load(f) or {})

    # Build PathSettings
    path_cfg = raw_settings.get("paths", {})
    path_settings = PathSettings(**{k: v for k, v in path_cfg.items() if hasattr(PathSettings, k)})

    # Extract LLM config
    llm_cfg = raw_agents.get("llm", {})

    settings = Settings(
        paths=path_settings,
        processing=raw_settings.get("processing", {}),
        models=raw_settings.get("models", {}),
        api=raw_settings.get("api", {}),
        dashboard=raw_settings.get("dashboard", {}),
        llm_provider=llm_cfg.get("default_provider", os.getenv("LLM_PROVIDER", "gemini")),
        llm_model=llm_cfg.get("default_model", os.getenv("LLM_MODEL", "gemini-2.0-flash")),
        llm_temperature=float(llm_cfg.get("temperature", 0.3)),
        llm_max_tokens=int(llm_cfg.get("max_tokens", 4096)),
        project_root=root,
    )

    # Ensure data directories
    settings.paths.ensure_dirs(root)

    return settings


# Singleton for convenience
_settings: Optional[Settings] = None


def get_settings(**kwargs) -> Settings:
    global _settings
    if _settings is None:
        _settings = load_settings(**kwargs)
    return _settings
