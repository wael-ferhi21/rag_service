"""FastAPI application for the FIT-IN RAG service."""
from __future__ import annotations

import os
from dotenv import load_dotenv

# CRITICAL FIX: Load environment variables BEFORE importing internal core modules
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from core.memory_manager import clear_memory
from core.rag_chain import build_and_run_chain
from core.retriever import loaded_index_names, preload_indexes
from core.user_context import get_user_context
from models.request import ChatRequest, ChatResponse

app = FastAPI(title="FIT-IN RAG Service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event() -> None:
    """Preload available FAISS indexes when the API starts."""
    preload_indexes()


@app.post("/rag/query", response_model=ChatResponse)
async def query_coach(request: ChatRequest) -> ChatResponse:
    try:
        if request.user_context is None:
            request.user_context = await get_user_context(request.user_id)

        result = build_and_run_chain(request)
        return ChatResponse(
            answer=result["answer"],
            sources=result.get("sources", []),
            session_id=request.session_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/rag/session/{user_id}/{session_id}")
async def delete_session(user_id: str, session_id: str) -> dict:
    clear_memory(user_id, session_id)
    return {"cleared": True}


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "indexes_loaded": loaded_index_names()}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("RAG_SERVICE_PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)