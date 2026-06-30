"""Ingest health data (text + filtered medical CSV) into a FAISS index.

Filters PubMed articles to only those relevant to fitness, exercise, nutrition, and wellness topics.
"""
import os
import re
from pathlib import Path
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "health"
INDEX_DIR = BASE_DIR / "indexes" / "health.faiss"

_MESH_PATTERN = (
    r"(?i)(exercise|sport|physical\s*fitness|athletic|strength\s*training"
    r"|endurance|resistance\s*train|muscle|weight\s*(loss|management)"
    r"|obesity|diet|nutrition|meal|calor|protein|carbohydrate|fat\s*metabolism"
    r"|sleep|recovery|metabolic|cardiovascular|heart\s*rate|blood\s*pressure"
    r"|body\s*composition|bmi|glycemic|insulin|cholesterol|inflammation"
    r"|hydration|electrolyte|vitamin|mineral|amino\s*acid|supplementation)"
)

_TITLE_EXCLUDE = (
    r"(?i)(cancer|tumor|neoplasm|carcinoma|surgery|chemotherap|radiation"
    r"|HIV|AIDS|hepatitis|tuberculosis|malaria|sepsis|transplant"
    r"|genetic\s*disorder|chromosomal|rare\s*disease)"
)


def _row_to_content(row) -> str:
    title = row.get("Title", "")
    abstract = row.get("abstractText", "")
    mesh = row.get("meshMajor", "")
    parts = [
        f"Title: {title}",
        f"Abstract: {abstract}",
    ]
    if mesh and mesh != "[]":
        terms = mesh.strip("[]").replace("'", "").split(", ")
        parts.append(f"Topics: {', '.join(terms[:8])}")
    return "\n".join(parts)


def run():
    docs = []
    if not DATA_DIR.exists():
        print("No health data folder, skipping")
        return

    # Process text files (simple, always relevant)
    for f in sorted(DATA_DIR.glob("*.txt")):
        text = f.read_text(encoding="utf-8")
        docs.append(Document(
            page_content=text,
            metadata={"source": f.name, "category": "health"},
        ))

    # Process CSV files (filtered medical articles)
    for f in sorted(DATA_DIR.glob("*.csv")):
        print(f"  Reading CSV {f.name}...")
        try:
            df = pd.read_csv(f, low_memory=False)
        except Exception as e:
            print(f"  Skipping CSV {f.name}: {e}")
            continue

        total = len(df)
        if "meshMajor" in df.columns:
            mesh_mask = df["meshMajor"].str.contains(_MESH_PATTERN, na=False)
            title_mask = ~df["Title"].str.contains(_TITLE_EXCLUDE, na=False, regex=True)
            relevant_rows = df[mesh_mask & title_mask]
        else:
            relevant_rows = df
        relevant_count = len(relevant_rows)
        print(f"    {total} total rows, {relevant_count} relevant after filtering")

        for _, row in relevant_rows.iterrows():
            content = _row_to_content(row)
            title = row.get("Title", "")
            docs.append(Document(
                page_content=content,
                metadata={
                    "source": f.name,
                    "category": "health",
                    "title": str(title)[:200],
                },
            ))

    if not docs:
        print("No health documents found")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    INDEX_DIR.parent.mkdir(parents=True, exist_ok=True)
    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(str(INDEX_DIR))
    print(f"Health index created with {len(chunks)} chunks from {len(docs)} docs")


if __name__ == "__main__":
    run()
