# Advanced AI RAG + Data Analyst Pipeline

This repository is a production-ready scaffold for an advanced Retrieval-Augmented Generation (RAG) system and autonomous AI Data Analyst.

## What is included

- `backend/` - FastAPI backend for document ingestion, RAG search, AI agent orchestration, and evaluation.
- `backend/app` - Modular Python application logic for vector search, local/open-source LLM support, and tool-based data analysis.
- `docker-compose.yml` - Compose file with backend and optional Qdrant vector database.
- `backend/Dockerfile` - Container definition for the FastAPI app.
- `backend/requirements.txt` - Python dependency list for local setup.
- `backend/tests/` - Test scaffolding for pipeline validation.

## Features

1. **Advanced RAG ingestion**
   - Document chunking for long PDF/text sources
   - Local Chroma vector store with persistent storage
   - Hybrid retrieval using vector similarity plus keyword boosting
   - Reranking for better relevance and citations

2. **AI Data Analyst Agent**
   - CSV / SQLite uploads
   - Automatic tool selection between Python, SQL, and chart generation
   - Structured JSON planning and self-correction loops for broken code

3. **Production readiness**
   - FastAPI backend with endpoints for ingestion, query, and analysis
   - Docker + Docker Compose support
   - Prompt tracking and response latency logging
   - Test suite for core utilities

## Getting started

1. Copy `.env.example` to `.env` and set your API keys.
2. Install dependencies:
   ```bash
   cd backend
   python -m pip install -r requirements.txt
   ```
3. Run locally:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
4. Optionally start with Docker Compose:
   ```bash
   docker compose up --build
   ```

## Notes

- The backend supports both OpenAI and Hugging Face / Ollama style models.
- For local evaluation, update `OPENAI_API_KEY` in `.env` or run with `USE_OPENAI=false`.
- PDF ingestion uses `pypdf`; CSV/SQL uploads are stored in `data/uploads`.

## Next steps

- Add Streamlit or Gradio front-end in `frontend/` if desired.
- Run the Streamlit demo with `python streamlit_app.py` from the `backend/` directory.
- Start the app using Docker Compose with `docker compose up --build` to launch both the backend and Streamlit UI.
- Read `DOCUMENTATION.md` for full architecture, design reasoning, and feature explanations.
- Extend evaluation metrics with LangSmith or TruLens.
- Add more advanced vector DB support for Qdrant or Pinecone.

## New production features implemented

- Multimodal model provider support: OpenAI, Hugging Face, and Ollama.
- LangChain-backed RAG retrieval chain for Chroma, Qdrant, and optional Pinecone.
- Prometheus metrics and `/metrics` endpoint for monitoring.
- Enhanced AI agent orchestration with tool planning, Python execution, and chart data generation.
- Evaluation helpers for hallucination detection and structured response validation.
