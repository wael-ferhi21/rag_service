"""Load FAISS indexes and create an EnsembleRetriever for the FIT-IN RAG service."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.retrievers import EnsembleRetriever

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[1]
INDEX_DIR = BASE_DIR / "indexes"
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

_CACHE: Dict[str, FAISS] = {}
_EMBEDDINGS_CACHE: Dict[str, HuggingFaceEmbeddings] = {}


def get_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Return a cached HuggingFace embeddings instance."""
    if model_name not in _EMBEDDINGS_CACHE:
        _EMBEDDINGS_CACHE[model_name] = HuggingFaceEmbeddings(model_name=model_name)
    return _EMBEDDINGS_CACHE[model_name]


def _index_path(index_name: str) -> Path:
    return INDEX_DIR / f"{index_name}.faiss"


def _load_index(index_name: str, embeddings: HuggingFaceEmbeddings) -> Optional[FAISS]:
    """Load one FAISS index from disk; skip gracefully if it is missing."""
    path = _index_path(index_name)
    cache_key = str(path)

    if cache_key in _CACHE:
        return _CACHE[cache_key]

    if not path.exists():
        print(f"Warning: FAISS index not found: {path}")
        return None

    try:
        vector_store = FAISS.load_local(
            str(path),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        _CACHE[cache_key] = vector_store
        return vector_store
    except Exception as exc:
        print(f"Warning: failed to load FAISS index {path}: {exc}")
        return None


def preload_indexes(embedding_model_name: str = DEFAULT_EMBEDDING_MODEL) -> List[str]:
    """Preload all available FAISS indexes and return loaded domain names."""
    embeddings = get_embeddings(embedding_model_name)
    loaded: List[str] = []
    for index_name in ["nutrition", "exercise", "health", "meals"]:
        if _load_index(index_name, embeddings) is not None:
            loaded.append(index_name)
    return loaded


def loaded_index_names() -> List[str]:
    """Return readable names of currently loaded FAISS indexes."""
    names: List[str] = []
    for cache_key in _CACHE.keys():
        names.append(Path(cache_key).name.replace(".faiss", ""))
    return sorted(set(names))


def get_ensemble_retriever(
    weights: Dict[str, float],
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> EnsembleRetriever:
    """Create an EnsembleRetriever from available FAISS indexes."""
    embeddings = get_embeddings(embedding_model_name)

    retrievers = []
    ensemble_weights: List[float] = []

    for index_name in ["nutrition", "exercise", "health", "meals"]:
        vector_store = _load_index(index_name, embeddings)
        if vector_store is None:
            continue
        retrievers.append(vector_store.as_retriever(search_kwargs={"k": 3}))
        ensemble_weights.append(float(weights.get(index_name, 0.25)))

    if not retrievers:
        raise RuntimeError(
            "No FAISS indexes available. Run: python -m ingestion.run_all_ingestion"
        )

    return EnsembleRetriever(retrievers=retrievers, weights=ensemble_weights)
