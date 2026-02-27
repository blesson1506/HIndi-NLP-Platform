# 🇮🇳 Hindi NLP Platform

End-to-end Hindi Natural Language Processing platform with agentic AI orchestration, built on a 1.5GB Hindi Wikipedia dump.

## 🏗️ Architecture

| Layer | Components |
|-------|-----------|
| **A. Datasets** | Wiki parser, tokenizer, n-grams, stop words, embeddings, morphology, transliteration |
| **B. Models** | POS tagger, NER, sentiment, text classifier, language ID (teacher-student distillation) |
| **C. Tools** | Chatbot (ReAct), RAG system, summarizer, spell checker, APIs, Streamlit demos |
| **D. Evaluation** | Readability analyzer, corpus statistics dashboard |

## 🚀 Quick Start

```bash
# 1. Create & activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Upgrade pip (required — old pip can't install from pyproject.toml)
pip install --upgrade pip

# 3. Install all dependencies
make install

# 4. Configure API keys
cp .env.example .env
# Edit .env with your GOOGLE_API_KEY or OPENAI_API_KEY

# 5. Run the full corpus pipeline (one-time — builds data into output_hindi_nlp/)
python run_standalone.py

# 6. Launch the interactive dashboard
make demo
# Opens at http://localhost:8501
```

### 🔄 Daily Usage (after initial setup)

After the first-time setup above, you only need:

```bash
source venv/bin/activate
make demo     # Launch dashboard at http://localhost:8501
make serve    # Launch API at http://localhost:8000
```

> **Note:** You do NOT need to re-run the corpus pipeline (`run_standalone.py`) each time.
> The generated data in `output_hindi_nlp/` persists on disk.

## 📂 Project Structure

```
├── config/              # YAML configs (settings, agent prompts)
├── src/
│   ├── core/            # Shared utilities (config, logging, Hindi text, storage)
│   ├── datasets/        # A. Data pipelines (wiki→corpus→tokens→n-grams)
│   ├── models/          # B. Supervised models (POS, NER, sentiment, etc.)
│   ├── tools/           # C. Applications (chatbot, RAG, APIs, demos)
│   └── evaluation/      # D. Analysis (readability, dashboard)
├── agents/              # LangGraph agent orchestration
├── scripts/             # CLI entry points
├── tests/               # Unit tests
├── data/                # Generated data (gitignored)
└── docker/              # Containerization
```

## 🔧 Key Commands

| Command | Description |
|---------|-------------|
| `make install` | Install all dependencies |
| `make corpus-sample` | Build corpus from 500 wiki pages (fast dev) |
| `make corpus` | Full corpus pipeline |
| `make train` | Train all supervised models |
| `make serve` | Launch FastAPI sentiment API |
| `make demo` | Launch Streamlit dashboard |
| `make test` | Run unit tests |
| `make clean` | Remove generated data |

## 🔑 Configuration

- **`config/settings.yaml`** — Paths, thresholds, model hyperparameters
- **`config/agents.yaml`** — LLM settings, prompt templates, agent configs
- **`.env`** — API keys (`GOOGLE_API_KEY`, `OPENAI_API_KEY`)

## 🐳 Docker

```bash
# Run full pipeline
docker-compose -f docker/docker-compose.yaml up pipeline

# Run API + Dashboard
docker-compose -f docker/docker-compose.yaml up api dashboard
```

## 📊 Pipeline Flow

```
Wiki XML → Parse → Clean → Dedup → Tokenize → N-grams → Stop Words
                                                  ↓
                                         Embeddings → FAISS Index
                                                  ↓
                                    Labels (LLM) → Train Models
                                                  ↓
                                        APIs / Demos / Dashboard
```

## ⚙️ Tech Stack

- **LLM**: Gemini / GPT-4 via LangChain
- **Orchestration**: LangGraph multi-agent workflows
- **ML**: PyTorch, HuggingFace Transformers, sentence-transformers
- **Embeddings**: LaBSE, IndicBERT, FastText
- **Search**: FAISS (IVF-HNSW)
- **API**: FastAPI + Uvicorn
- **UI**: Streamlit + Plotly
- **Storage**: Parquet (PyArrow)
