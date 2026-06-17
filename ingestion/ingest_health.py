"""Ingest health text files into FAISS index."""
import os
from pathlib import Path
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "health"
INDEX_DIR = BASE_DIR / "indexes" / "health.faiss"


def run():
    docs = []
    if not DATA_DIR.exists():
        print("No health data folder, skipping")
        return

    for f in DATA_DIR.glob("*.txt"):
        text = f.read_text(encoding="utf-8")
        docs.append(Document(page_content=text, metadata={"source": f.name, "category": "health"}))

    if not docs:
        print("No health documents found")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    INDEX_DIR.parent.mkdir(parents=True, exist_ok=True)
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(str(INDEX_DIR))
    print(f"Health index created with {len(chunks)} chunks")


if __name__ == "__main__":
    run()
