"""Load FAISS indexes and create a weighted ensemble retriever for the FIT-IN RAG service."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[1]
INDEX_DIR = BASE_DIR / "indexes"
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

_CACHE: Dict[str, FAISS] = {}
_EMBEDDINGS_CACHE: Dict[str, HuggingFaceEmbeddings] = {}


def get_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> Optional[HuggingFaceEmbeddings]:
    """Return a cached HuggingFace embeddings instance. Returns None if unavailable."""
    if model_name in _EMBEDDINGS_CACHE:
        return _EMBEDDINGS_CACHE[model_name]
    try:
        _EMBEDDINGS_CACHE[model_name] = HuggingFaceEmbeddings(model_name=model_name)
        return _EMBEDDINGS_CACHE[model_name]
    except Exception as exc:
        print(f"Warning: failed to load embedding model '{model_name}': {exc}")
        return None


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
    if embeddings is None:
        return loaded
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


class WeightedEnsembleRetriever:
    """Weighted ensemble retriever using reciprocal rank fusion.
    
    Calls similarity_search directly on each FAISS index to avoid
    version conflicts with VectorStoreRetriever.
    """

    def __init__(self, stores: list[FAISS], weights: List[float], k: int = 4):
        self.stores = stores
        self.weights = weights
        self.k = k

    def get_relevant_documents(self, query: str) -> List[Document]:
        doc_scores: Dict[str, tuple[float, Document]] = {}

        for store, weight in zip(self.stores, self.weights):
            docs: List[Document] = store.similarity_search(query, k=3)
            for rank, doc in enumerate(docs):
                score = weight * (1.0 / (rank + 1))
                key = doc.page_content[:200]
                existing = doc_scores.get(key)
                if existing is None or existing[0] < score:
                    doc_scores[key] = (score, doc)

        sorted_docs = sorted(doc_scores.values(), key=lambda x: -x[0])
        return [doc for _, doc in sorted_docs[:self.k]]

    def invoke(self, query: str, config: Optional[Dict[str, Any]] = None, **kwargs: Any) -> List[Document]:
        return self.get_relevant_documents(query)


def get_ensemble_retriever(
    weights: Dict[str, float],
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    k: int = 4,
) -> Optional[WeightedEnsembleRetriever]:
    """Create a WeightedEnsembleRetriever from available FAISS indexes.
    Returns None if embeddings or all indexes are unavailable."""
    embeddings = get_embeddings(embedding_model_name)
    if embeddings is None:
        return None

    stores: List[FAISS] = []
    ensemble_weights: List[float] = []

    for index_name in ["nutrition", "exercise", "health", "meals"]:
        vector_store = _load_index(index_name, embeddings)
        if vector_store is None:
            continue
        stores.append(vector_store)
        ensemble_weights.append(float(weights.get(index_name, 0.25)))

    if not stores:
        return None

    return WeightedEnsembleRetriever(stores=stores, weights=ensemble_weights, k=k)
