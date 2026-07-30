# Advanced AI RAG + Data Analyst Pipeline

---

## Project Goals

- Build an Advanced RAG pipeline for document ingestion, chunking, vector search, and citation-aware answers
- Add autonomous AI data analysis for CSV/SQLite with structured JSON output
- Wrap the system with production-ready monitoring, evaluation, and deployment

---

## Key Components

- FastAPI backend
- Vector storage: Chroma, Qdrant, optional Pinecone
- LLM support: OpenAI, Hugging Face, Ollama
- Agent orchestration: CSV + SQLite analysis
- Monitoring: Prometheus-style metrics + prompt logs

---

## Advanced RAG Features

- Document ingestion: PDF/TXT/MD
- Chunking with overlap for long documents
- Hybrid retrieval: vector similarity + keyword reranking
- Answers with citations and source context
- Optional LangChain retrieval chain

---

## AI Agent Orchestration

- CSV and SQLite file uploads
- Structured JSON outputs for analysis responses
- Python execution sandbox for CSV data
- SQL generation and validation for SQLite
- Self-correction loop for malformed LLM output

---

## Production Readiness

- FastAPI API layer with health, ingest, search, query, analyze, and metrics endpoints
- Docker Compose stack with backend, Qdrant, and Streamlit UI services
- Prompt logging and latency tracking
- Hallucination detection + evaluation helpers

---

## Deployment Options

1. Local backend with `uvicorn`
2. Streamlit demo via `python streamlit_app.py`
3. Docker Compose: `docker compose up --build`

---

## Architecture Summary

- `backend/app/main.py`: API routes and orchestration
- `backend/app/vector_store.py`: hybrid retrieval and DB abstraction
- `backend/app/llm_client.py`: multi-provider LLM wrapper
- `backend/app/agent_manager.py`: agent workflow and validation
- `backend/app/metrics.py`: Prometheus-compatible metrics
- `backend/streamlit_app.py`: frontend demo

---

## Design Decisions

- Use Chroma by default for local persistence
- Support Qdrant for production vector storage
- Enable Pinecone optionally through LangChain
- Support both cloud and self-hosted LLM inference
- Keep LangChain optional to reduce dependency risk

---

## What’s Included

- Document ingestion + chunking
- Hybrid retrieval + reranking
- Citation-aware answer generation
- CSV/SQLite AI analysis agents
- Monitoring, evaluation, and test coverage
- Streamlit demo and Docker Compose deployment

---

## Next Improvements

- Add richer LangChain tool registry
- Improve execution sandboxing
- Add LangSmith/Phoenix/TruLens evaluation
- Add a richer frontend dashboard
- Add more dataset ingestion formats

---

## How to Use

- Install dependencies: `cd backend && python -m pip install -r requirements.txt`
- Run local API: `uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload`
- Run Streamlit UI: `python streamlit_app.py`
- Run Docker Compose: `docker compose up --build`
