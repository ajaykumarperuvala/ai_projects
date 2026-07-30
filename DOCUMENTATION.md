# Advanced AI RAG + Data Analyst Pipeline Documentation

## Project Overview

This repository implements a production-ready backend for a Retrieval-Augmented Generation (RAG) system and an autonomous AI Data Analyst. It is designed to support:

- document ingestion and chunking for long files such as PDFs
- vector embedding storage in Chroma, Qdrant, or Pinecone
- hybrid retrieval and reranking for higher-quality results
- citation-aware LLM answering
- CSV and SQLite analysis agents with tool-driven workflows
- evaluation and monitoring for prompt usage and hallucination checks
- a lightweight Streamlit front-end demo

## Architecture

### 1. Backend API

The core backend is built with FastAPI. It exposes endpoints for:

- `/ingest` - upload PDF/TXT/MD and ingest into a vector store
- `/search` - run vector or hybrid retrieval
- `/query` - answer a question using retrieved context plus citations
- `/query_chain` - optional LangChain-based retrieval chain
- `/analyze_csv` - structured AI analysis of CSV files
- `/analyze_sqlite` - structured AI analysis of SQLite databases
- `/metrics` - Prometheus-compatible monitoring metrics

### 2. Retrieval and Vector Store

The vector store implementation supports:

- Chroma as the default persistent local store
- Qdrant as an optional external vector database
- Pinecone optionally via LangChain when available

The retrieval layer implements a hybrid reranking strategy by combining vector similarity search with keyword hits. This improves relevance for query-specific information retrieval.

### 3. LLM Provider Layer

The LLM client supports multiple providers:

- OpenAI
- Hugging Face local/open-source models
- Ollama

This enables the application to work in both cloud-based and self-hosted inference environments.

### 4. AI Agent Orchestration

The agent manager is built to:

- parse CSV and SQLite schema/data
- generate structured JSON output with keys like `summary`, `insights`, `actions`, `raw_code`, and `error`
- execute generated Python code safely against uploaded CSV data
- generate and validate SQL queries for SQLite datasets
- retry and self-correct invalid JSON outputs from the model

### 5. Monitoring and Evaluation

The project includes two monitoring layers:

- prompt logging in `backend/data/prompt_logs.json`
- Prometheus-style metrics in `backend/app/metrics.py`

Evaluation helpers identify possible hallucination signals, such as uncertain language or missing citations.

### 6. Frontend Demo

A simple Streamlit app is provided in `backend/streamlit_app.py` for:

- document ingestion
- RAG querying
- CSV/SQLite analysis

A Gradio demo also exists in `backend/gradio_app.py` as an alternate UI option.

## Design Decisions and Reasoning

### Why not full LangChain / LlamaIndex everywhere?

**Considered:** full LangChain or LlamaIndex integration for the entire pipeline.

**Chosen:** keep the core retrieval and vector store implementation lightweight, with optional LangChain support for the retrieval chain.

**Reasoning:**
- LangChain dependencies can be brittle and version-sensitive.
- Direct control over `chromadb`, `qdrant_client`, and the embedding flow results in a more predictable app.
- Optional LangChain integration still allows a familiar retrieval chain when the environment supports it.

### Why Chroma + Qdrant + optional Pinecone?

**Considered:** Pinecone-only, Chroma-only, or Qdrant-only.

**Chosen:** Chroma default, Qdrant optional, Pinecone optional.

**Reasoning:**
- Chroma offers a local, easy-to-run experience for development.
- Qdrant gives a strong production vector database alternative.
- Pinecone is supported as an optional provider for broader enterprise compatibility without making it mandatory.

### Why OpenAI + Hugging Face + Ollama?

**Considered:** OpenAI-only or Hugging Face-only.

**Chosen:** multi-provider support.

**Reasoning:**
- OpenAI remains the easiest and most reliable inference path.
- Hugging Face provides an open-source fallback for self-hosted deployments.
- Ollama support adds compatibility with emerging local chat inference services.

### Why hybrid search and reranking?

**Considered:** plain vector search only.

**Chosen:** keyword-augmented reranking.

**Reasoning:**
- Vector search alone can miss phrase-level precision.
- Keyword hits boost results that contain strong query terms.
- This creates a pragmatic balance of semantic relevance and lexical match.

### Why structured JSON output for agents?

**Considered:** free-form text responses.

**Chosen:** structured JSON output with validation.

**Reasoning:**
- Structured outputs make downstream consumption deterministic.
- It enables the app to validate, inspect, and correct malformed responses.
- It supports safe automation and integration with UIs or dashboards.

### Why Streamlit + Gradio demos?

**Considered:** no UI, pure backend only.

**Chosen:** add lightweight demonstrators.

**Reasoning:**
- Streamlit is fast to build and user-friendly for demoing data workflows.
- Gradio provides an alternative developer-friendly interface.
- Both options showcase usability without requiring a large frontend investment.

### Why Prometheus-style metrics over LangSmith/Phoenix?

**Considered:** LangSmith, Phoenix, or custom monitoring.

**Chosen:** Prometheus client metrics plus logs.

**Reasoning:**
- Prometheus is lightweight and broadly compatible with existing observability stacks.
- LangSmith/Phoenix are powerful but would require additional vendor dependencies and accounts.
- Metrics plus prompt logs provide a practical production-ready observability foundation.

## Running the Project

### Local backend

```bash
cd backend
python -m pip install -r requirements.txt
cp .env.example .env
# configure your API keys and provider settings
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Running the Streamlit demo

```bash
cd backend
python streamlit_app.py
```

### Running Docker Compose

```bash
docker compose up --build
```

Then visit:
- `http://localhost:8000` for the API
- `http://localhost:7860` for the Streamlit UI
- `http://localhost:6333` for Qdrant

## Options Considered and Stable Defaults

### Model provider options

- `openai` — default, easiest for production and API-based responses.
- `huggingface` — best for local/self-hosted open-source inference.
- `ollama` — good for local Ollama deployments.

### Vector DB options

- `chroma` — default local persistence.
- `qdrant` — optional external vector database.
- `pinecone` — optional enterprise-grade cloud vector database.

### Ingestion options

- PDF/Text/Markdown ingestion via `pypdf` and chunking.
- No current support for Word/docx, but the architecture can extend to it.

### Agent orchestration options

- CSV analysis with Python execution and structured JSON.
- SQLite analysis with SQL generation and safe execution.
- Future extension could add chart rendering, visualization, and more tool plugins.

## What remains to improve

- deeper LangChain chain support and a robust tool registry
- stronger sandboxing for Python execution
- more advanced hallucination evaluation metrics and prompt auditing
- richer production dashboard for prompt costs and model performance
- optional frontend service separation with a dedicated UI Dockerfile

## File Reference

- `backend/app/main.py` — FastAPI routes and orchestration
- `backend/app/vector_store.py` — vector store abstraction and hybrid search
- `backend/app/llm_client.py` — multi-provider LLM wrapper
- `backend/app/agent_manager.py` — CSV/SQLite agent evaluation and execution
- `backend/app/metrics.py` — Prometheus metrics tracking
- `backend/app/evaluation.py` — hallucination and response validation
- `backend/app/rag_chain.py` — optional LangChain retrieval chain
- `backend/streamlit_app.py` — demo UI
- `backend/gradio_app.py` — alternate demo UI
- `docker-compose.yml` — backend, Qdrant, and Streamlit stacking
- `backend/tests/` — core test coverage
