# FIT-IN RAG Service — Quick Start

This directory implements a light-weight Retrieval-Augmented Generation (RAG) microservice for the FIT-IN project.

Prereqs
- Python 3.11+
- Node (for backend integration examples)

Install

```bash
cd rag_service
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

Populate environment

Copy `.env.example` → `.env` and set `GEMINI_API_KEY` and `MONGODB_URI`.

Ingest knowledge base (optional, safe to skip in dev)

```bash
python -m rag_service.ingestion.run_all_ingestion
```

Run the service

```bash
cd rag_service
uvicorn main:app --reload --port 8000
```

Endpoints
- `POST /rag/query` — Chat request (see `models/request.py`)
- `DELETE /rag/session/{user_id}/{session_id}` — Clear in-memory session
- `GET /health` — Health check and loaded index names

Backend integration
- See `backend_integration/ragService.ts` and `coachRoutes.ts` for example usage.

Notes
- FAISS indexes are saved under `rag_service/indexes/` (gitignored).
- Embeddings use `sentence-transformers/all-MiniLM-L6-v2` by default.
- The Python RAG service expects the Node backend to handle authentication; no auth is implemented here.
