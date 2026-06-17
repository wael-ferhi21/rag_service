"""Ingest meals JSON/CSV into FAISS index."""
import os
from pathlib import Path
import json
import pandas as pd
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "meals"
INDEX_DIR = BASE_DIR / "indexes" / "meals.faiss"


def run():
    docs = []
    if not DATA_DIR.exists():
        print("No meals data folder, skipping")
        return

    for f in DATA_DIR.iterdir():
        if f.suffix.lower() == ".json":
            try:
                arr = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            for plan in arr:
                # expand each meal
                meals = plan.get("meals") or []
                for meal in meals:
                    content = f"Plan: {plan.get('name')}\nMeal: {meal}\nCalories: {meal.get('calories') if isinstance(meal, dict) else 'n/a'}"
                    docs.append(Document(page_content=content, metadata={"source": f.name, "category": "meals", "goal_type": plan.get("goal_type")}))
        elif f.suffix.lower() == ".csv":
            try:
                df = pd.read_csv(f)
            except Exception:
                continue
            for _, row in df.iterrows():
                content = "\n".join([f"{col}: {row.get(col)}" for col in df.columns])
                docs.append(Document(page_content=content, metadata={"source": f.name, "category": "meals"}))

    if not docs:
        print("No meals documents found")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    INDEX_DIR.parent.mkdir(parents=True, exist_ok=True)
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(str(INDEX_DIR))
    print(f"Meals index created with {len(chunks)} chunks")


if __name__ == "__main__":
    run()
