"""Ingest meals JSON/CSV into a FAISS index with structured content.

Handles:
  - JSON meal plans (with "meals" array + "name" + "goal_type")
  - CSV recipe datasets with hundreds of tag columns (extracts meaningful + tags)
"""
import os
import json
from pathlib import Path
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "meals"
INDEX_DIR = BASE_DIR / "indexes" / "meals.faiss"

BASE_COLS = {"title", "rating", "calories", "protein", "fat", "sodium"}


def _build_recipe_content(row, active_tags) -> str:
    parts = [
        f"Recipe: {row.get('title', '')}",
    ]
    rating = row.get("rating")
    if rating and not pd.isna(rating):
        parts.append(f"Rating: {rating}/5")
    for col in ("calories", "protein", "fat", "sodium"):
        val = row.get(col)
        if val is not None and not pd.isna(val):
            unit = "g" if col in ("protein", "fat") else "kcal" if col == "calories" else "mg"
            parts.append(f"{col.capitalize()}: {val} {unit}")
    if active_tags:
        parts.append(f"Tags: {', '.join(sorted(active_tags)[:15])}")
    return "\n".join(parts)


def _process_json(f, docs):
    try:
        arr = json.loads(f.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"  Skipping JSON {f.name}: {e}")
        return
    for plan in arr:
        meals = plan.get("meals") or []
        plan_name = plan.get("name", "")
        for meal in meals:
            name = meal.get("name", "") if isinstance(meal, dict) else str(meal)
            cals = meal.get("calories", "") if isinstance(meal, dict) else ""
            content = f"Plan: {plan_name}\nMeal: {name}\nCalories: {cals}"
            docs.append(Document(
                page_content=content,
                metadata={"source": f.name, "category": "meals", "goal_type": plan.get("goal_type", "")},
            ))


def _process_csv(f, docs):
    try:
        df = pd.read_csv(f, low_memory=False)
    except Exception as e:
        print(f"  Skipping CSV {f.name}: {e}")
        return

    all_cols = set(df.columns)
    tag_cols = [c for c in all_cols if c not in BASE_COLS]

    for _, row in df.iterrows():
        active = [c for c in tag_cols if row.get(c) == 1.0]
        content = _build_recipe_content(row, active)
        title = row.get("title", "")
        docs.append(Document(
            page_content=content,
            metadata={
                "source": f.name,
                "category": "meals",
                "title": str(title),
                "calories": row.get("calories"),
            },
        ))


def run():
    docs = []
    if not DATA_DIR.exists():
        print("No meals data folder, skipping")
        return

    for f in sorted(DATA_DIR.iterdir()):
        if f.suffix.lower() == ".json":
            _process_json(f, docs)
        elif f.suffix.lower() == ".csv":
            _process_csv(f, docs)

    if not docs:
        print("No meals documents found")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    INDEX_DIR.parent.mkdir(parents=True, exist_ok=True)
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(str(INDEX_DIR))
    print(f"Meals index created with {len(chunks)} chunks from {len(docs)} docs")


if __name__ == "__main__":
    run()
