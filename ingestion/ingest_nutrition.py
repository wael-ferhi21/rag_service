"""Ingest nutrition CSVs and text files into FAISS index."""
import os
from pathlib import Path
import pandas as pd
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "nutrition"
INDEX_DIR = BASE_DIR / "indexes" / "nutrition.faiss"


def run():
    docs = []
    if not DATA_DIR.exists():
        print("No nutrition data folder, skipping")
        return

    for f in DATA_DIR.iterdir():
        if f.suffix.lower() in {".csv"}:
            try:
                df = pd.read_csv(f)
            except Exception:
                continue
            for _, row in df.iterrows():
                food = row.get("food_name") or row.get("name") or "unknown"
                content = "\n".join([f"{col}: {row.get(col)}" for col in df.columns])
                docs.append(Document(page_content=content, metadata={"source": f.name, "category": "nutrition", "food": food}))
        elif f.suffix.lower() in {".txt"}:
            text = f.read_text(encoding="utf-8")
            docs.append(Document(page_content=text, metadata={"source": f.name, "category": "nutrition"}))

    if not docs:
        print("No nutrition documents found")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    INDEX_DIR.parent.mkdir(parents=True, exist_ok=True)
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(str(INDEX_DIR))
    print(f"Nutrition index created with {len(chunks)} chunks")


if __name__ == "__main__":
    run()
