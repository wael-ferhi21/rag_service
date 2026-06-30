"""Ingest nutrition CSV data into a FAISS index with structured nutrient profiles.

Handles detailed food composition CSVs with 70+ columns (macros, vitamins, minerals, amino acids).
"""
import os
from pathlib import Path
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "nutrition"
INDEX_DIR = BASE_DIR / "indexes" / "nutrition.faiss"

# Key columns we care about for the fitness coach
KEY_COLS = [
    "name", "serving_size", "calories",
    "protein", "carbohydrate", "fiber", "sugars",
    "total_fat", "saturated_fat", "cholesterol", "sodium",
    "vitamin_a", "vitamin_c", "vitamin_d", "vitamin_e", "vitamin_k",
    "calcium", "irom", "magnesium", "phosphorous", "potassium",
    "zink", "caffeine",
]


def _row_to_content(row) -> str:
    name = row.get("name", "Unknown")
    parts = [f"Food: {name}"]

    serving = row.get("serving_size")
    if serving and not pd.isna(serving):
        parts.append(f"Serving: {serving}")

    # Macros first
    for col in ("calories", "protein", "carbohydrate", "fiber", "sugars", "total_fat", "saturated_fat", "cholesterol", "sodium"):
        val = row.get(col)
        if val is not None and not pd.isna(val) and val != 0:
            parts.append(f"  {col.replace('_', ' ').title()}: {val}")

    # Key vitamins & minerals (only non-zero)
    vparts = []
    for col in KEY_COLS[9:]:
        val = row.get(col)
        if val is not None and not pd.isna(val) and val != 0 and val != "0":
            vparts.append(f"{col.replace('_', ' ').title()}: {val}")
    if vparts:
        parts.append("  " + " | ".join(vparts[:8]))

    return "\n".join(parts)


def run():
    docs = []
    if not DATA_DIR.exists():
        print("No nutrition data folder, skipping")
        return

    for f in sorted(DATA_DIR.iterdir()):
        if f.suffix.lower() == ".csv":
            try:
                df = pd.read_csv(f, low_memory=False)
            except Exception as e:
                print(f"  Skipping CSV {f.name}: {e}")
                continue

            for _, row in df.iterrows():
                content = _row_to_content(row)
                name = row.get("name") or row.get("food_name") or "unknown"
                docs.append(Document(
                    page_content=content,
                    metadata={"source": f.name, "category": "nutrition", "food": str(name)},
                ))

        elif f.suffix.lower() in {".txt"}:
            text = f.read_text(encoding="utf-8")
            docs.append(Document(
                page_content=text,
                metadata={"source": f.name, "category": "nutrition"},
            ))

    if not docs:
        print("No nutrition documents found")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    INDEX_DIR.parent.mkdir(parents=True, exist_ok=True)
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(str(INDEX_DIR))
    print(f"Nutrition index created with {len(chunks)} chunks from {len(docs)} docs")


if __name__ == "__main__":
    run()
