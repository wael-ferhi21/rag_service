"""Ingest exercise data (JSON + CSV) into a FAISS index with structured content."""
import os
import json
from pathlib import Path
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "exercise"
INDEX_DIR = BASE_DIR / "indexes" / "exercise.faiss"

EXERCISE_CSV_COLS = ["Title", "Desc", "Type", "BodyPart", "Equipment", "Level"]


def _row_to_content(row) -> str:
    parts = [
        f"Exercise: {row.get('Title', '')}",
        f"Type: {row.get('Type', '')}",
        f"Target Muscles: {row.get('BodyPart', '')}",
        f"Equipment: {row.get('Equipment', '')}",
        f"Difficulty: {row.get('Level', '')}",
        f"Description: {row.get('Desc', '')}",
    ]
    return "\n".join(p for p in parts if not p.endswith(": "))


def run():
    docs = []
    if not DATA_DIR.exists():
        print("No exercise data folder, skipping")
        return

    for f in sorted(DATA_DIR.iterdir()):
        if f.suffix.lower() == ".json":
            try:
                arr = json.loads(f.read_text(encoding="utf-8"))
            except Exception as e:
                print(f"  Skipping JSON {f.name}: {e}")
                continue
            for obj in arr:
                content = _row_to_content(obj)
                docs.append(Document(
                    page_content=content,
                    metadata={"source": f.name, "category": "exercise", "name": obj.get("name") or obj.get("Title", "")},
                ))

        elif f.suffix.lower() == ".csv":
            try:
                df = pd.read_csv(f)
            except Exception as e:
                print(f"  Skipping CSV {f.name}: {e}")
                continue

            # detect column layout
            available = [c for c in EXERCISE_CSV_COLS if c in df.columns]
            for _, row in df.iterrows():
                content = _row_to_content(row)
                name = row.get("Title", row.get("name", ""))
                docs.append(Document(
                    page_content=content,
                    metadata={"source": f.name, "category": "exercise", "name": str(name)},
                ))

    if not docs:
        print("No exercise documents found")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    INDEX_DIR.parent.mkdir(parents=True, exist_ok=True)
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(str(INDEX_DIR))
    print(f"Exercise index created with {len(chunks)} chunks from {len(docs)} docs")


if __name__ == "__main__":
    run()
