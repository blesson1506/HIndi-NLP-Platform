.PHONY: install corpus train serve demo test clean

# ─── Setup ───────────────────────────────────────────────────────
install:
	pip install -e ".[dev]"
	python -c "import nltk; nltk.download('punkt')"

# ─── Data Pipeline ───────────────────────────────────────────────
corpus:
	python scripts/build_corpus.py --config config/settings.yaml

corpus-sample:
	python scripts/build_corpus.py --config config/settings.yaml --sample-size 500

# ─── Model Training ─────────────────────────────────────────────
train:
	python scripts/train_models.py --config config/settings.yaml

# ─── Serving ─────────────────────────────────────────────────────
serve:
	python scripts/serve_api.py

demo:
	python scripts/launch_demo.py

# ─── Testing ─────────────────────────────────────────────────────
test:
	pytest tests/ -v --tb=short

lint:
	ruff check src/ agents/ tests/
	ruff format --check src/ agents/ tests/

# ─── Utilities ───────────────────────────────────────────────────
clean:
	rm -rf data/raw data/processed data/tokenized data/frequencies
	rm -rf data/embeddings data/models data/faiss_index
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
