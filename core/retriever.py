"""Load FAISS indexes and create an EnsembleRetriever.
"""
import os
from typing import Dict, Optional
from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.retrievers import EnsembleRetriever

_CACHE: Dict[str, FAISS] = {}


def _load_index(path: str, embeddings: HuggingFaceEmbeddings) -> Optional[FAISS]:
    if path in _CACHE:
        return _CACHE[path]
    if not os.path.exists(path):
        print(f"Warning: index path not found: {path}")
        return None
    try:
        vs = FAISS.load_local(path, embeddings)
        _CACHE[path] = vs
        return vs
    except Exception as e:
        print(f"Warning: failed to load index {path}: {e}")
        return None


def get_ensemble_retriever(weights: Dict[str, float], embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> EnsembleRetriever:
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)
    index_map = {
        "nutrition": os.path.join("rag_service", "indexes", "nutrition.faiss"),
        "exercise": os.path.join("rag_service", "indexes", "exercise.faiss"),
        "health": os.path.join("rag_service", "indexes", "health.faiss"),
        "meals": os.path.join("rag_service", "indexes", "meals.faiss"),
    }

    retrievers = []
    ensemble_weights = []

    for key, path in index_map.items():
        vs = _load_index(path, embeddings)
        if vs is None:
            continue
        retrievers.append(vs.as_retriever(search_kwargs={"k": 3}))
        ensemble_weights.append(weights.get(key, 0.25))

    if not retrievers:
        raise RuntimeError("No FAISS indexes available for retrieval")

    return EnsembleRetriever(retrievers=retrievers, weights=ensemble_weights)
