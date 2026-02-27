#!/usr/bin/env python3
"""
Launch FastAPI service for sentiment analysis and other APIs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    import uvicorn
    from src.core.config import load_settings

    settings = load_settings()
    api_cfg = settings.api

    print("═══ Hindi NLP API Server ═══")
    print(f"Starting on {api_cfg.get('host', '0.0.0.0')}:{api_cfg.get('port', 8000)}")

    uvicorn.run(
        "src.tools.sentiment_api:app",
        host=api_cfg.get("host", "0.0.0.0"),
        port=api_cfg.get("port", 8000),
        reload=True,
    )


if __name__ == "__main__":
    main()
