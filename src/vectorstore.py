from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

DB_DIR = Path("chroma_db")


def build_or_load_vectorstore(chunks: List[Document]) -> Chroma:
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Persist so you don't re-embed every run
    vectordb = Chroma(
        collection_name="trustworthy_ai_rag",
        persist_directory=str(DB_DIR),
        embedding_function=embeddings,
    )

    # If empty, add documents
    existing = vectordb._collection.count()
    if existing == 0:
        # Use stable IDs so reruns don't duplicate (chunk_id exists)
        ids = [f"chunk-{c.metadata.get('chunk_id')}" for c in chunks]
        vectordb.add_documents(chunks, ids=ids)
        vectordb.persist()

    return vectordb
