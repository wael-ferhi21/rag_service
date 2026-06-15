"""FastAPI application for the FIT-IN RAG service.
Endpoints:
- POST /rag/query
- DELETE /rag/session/{user_id}/{session_id}
- GET /health
"""
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from models.request import ChatRequest, ChatResponse
from core.rag_chain import build_and_run_chain
from core.memory_manager import clear_memory
from core.retriever import _CACHE

load_dotenv()

app = FastAPI(title="FIT-IN RAG Service")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]) 


@app.post("/rag/query", response_model=ChatResponse)
async def query_coach(request: ChatRequest):
    try:
        res = build_and_run_chain(request)
        return ChatResponse(answer=res["answer"], sources=res["sources"], session_id=request.session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/rag/session/{user_id}/{session_id}")
async def delete_session(user_id: str, session_id: str):
    clear_memory(user_id, session_id)
    return {"cleared": True}


@app.get("/health")
async def health():
    indexes_loaded = list(_CACHE.keys())
    return {"status": "ok", "indexes_loaded": indexes_loaded}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("RAG_SERVICE_PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
