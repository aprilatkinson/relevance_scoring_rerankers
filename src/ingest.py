from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class IngestConfig:
    podcast_dir: Path = Path("data/podcasts")
    act_dir: Path = Path("data/eu_ai_act")
    chunk_size: int = 1000
    chunk_overlap: int = 150


def _load_podcast_txts(podcast_dir: Path) -> List[Document]:
    docs: List[Document] = []
    for fp in sorted(podcast_dir.glob("**/*.txt")):
        loaded = TextLoader(str(fp), encoding="utf-8").load()
        for d in loaded:
            d.metadata.update(
                {
                    "source_type": "podcast",
                    "source_file": fp.name,
                    "source_path": str(fp),
                }
            )
        docs.extend(loaded)
    return docs


def _load_eu_ai_act_pdfs(act_dir: Path) -> List[Document]:
    docs: List[Document] = []
    for fp in sorted(act_dir.glob("**/*.pdf")):
        loaded = PyPDFLoader(str(fp)).load()
        # PyPDFLoader returns one Document per page with metadata like {"page": 0, ...}
        for d in loaded:
            d.metadata.update(
                {
                    "source_type": "eu_ai_act",
                    "source_file": fp.name,
                    "source_path": str(fp),
                }
            )
        docs.extend(loaded)
    return docs


def load_raw_documents(cfg: IngestConfig) -> List[Document]:
    podcast_docs = _load_podcast_txts(cfg.podcast_dir)
    act_docs = _load_eu_ai_act_pdfs(cfg.act_dir)
    return podcast_docs + act_docs


def chunk_documents(docs: List[Document], cfg: IngestConfig) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    # Add chunk_id for traceability
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    return chunks
