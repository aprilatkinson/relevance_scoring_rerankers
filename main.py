from __future__ import annotations

import os
from dotenv import load_dotenv

from src.ingest import IngestConfig, load_raw_documents, chunk_documents
from src.vectorstore import build_or_load_vectorstore
from src.retrieval_baseline import (
    baseline_search,
    print_results,
    retrieve_then_rerank,
)
from src.rerank import CrossEncoderReranker


# Update this if you want to exclude noisy "about the act" PDFs.
# If you later add the *actual EU AI Act text* PDFs, you can remove this exclude
# and instead filter positively by those filenames.
NOISY_EU_ACT_FILES = {
    "Living_Repository_AI_Literacy_Practices_Update_16042025_UqmogIt2HpLVokdcuzJL4mDvHk8_112203.pdf"
}


def build_act_where(exclude_files: set[str] | None = None) -> dict:
    """
    Build a Chroma metadata filter for EU AI Act sources.
    We also optionally exclude known noisy files that talk *about* the Act
    rather than being the Act text itself.
    """
    where: dict = {"source_type": "eu_ai_act"}
    if exclude_files:
        # Chroma "where" supports simple operators like $ne.
        # If you need multiple excludes, easiest is to run multiple searches OR
        # store a boolean flag in metadata during ingest (recommended long-term).
        # Here we just exclude one common noisy file if present.
        if len(exclude_files) == 1:
            where["source_file"] = {"$ne": next(iter(exclude_files))}
    return where


def main() -> None:
    load_dotenv()
    print("OPENAI KEY loaded:", bool(os.getenv("OPENAI_API_KEY")))

    cfg = IngestConfig()
    raw_docs = load_raw_documents(cfg)
    print("raw docs:", len(raw_docs))

    chunks = chunk_documents(raw_docs, cfg)
    print("chunks:", len(chunks))

    vectordb = build_or_load_vectorstore(chunks)
    print("vectorstore count:", vectordb._collection.count())

    reranker = CrossEncoderReranker()

    # --- Primary demo query ---
    query = "What does the EU AI Act say about high-risk AI system obligations?"

    # ---- Baseline Retrieval (no filter) ----
    docs = baseline_search(vectordb, query, k=5)
    print_results("BASELINE (no filter, no rerank)", query, docs)

    # ---- Baseline Retrieval (EU AI Act only) ----
    act_where = build_act_where(exclude_files=NOISY_EU_ACT_FILES)
    docs_act = baseline_search(vectordb, query, k=5, where=act_where)
    print_results("BASELINE + FILTER (EU AI Act only, noisy excluded)", query, docs_act)

    # ---- Baseline Retrieval (Podcast only) ----
    docs_podcast = baseline_search(vectordb, query, k=5, where={"source_type": "podcast"})
    print_results("BASELINE + FILTER (Podcast only)", query, docs_podcast)

    # ---- Reranked Retrieval (no filter) ----
    docs_rerank = retrieve_then_rerank(vectordb, query, reranker, fetch_k=25, top_k=5)
    print_results("RERANKED (no filter)", query, docs_rerank)

    # ---- Reranked Retrieval (EU AI Act only) ----
    docs_rerank_act = retrieve_then_rerank(
        vectordb,
        query,
        reranker,
        fetch_k=50,  # more recall inside the filtered set
        top_k=5,
        where=act_where,
    )
    print_results("RERANKED + FILTER (EU AI Act only, noisy excluded)", query, docs_rerank_act)

    # ---- Reranked Retrieval (Podcast only) ----
    docs_rerank_pod = retrieve_then_rerank(
        vectordb,
        query,
        reranker,
        fetch_k=30,
        top_k=5,
        where={"source_type": "podcast"},
    )
    print_results("RERANKED + FILTER (Podcast only)", query, docs_rerank_pod)

    # ---- Evaluation Queries ----
    eval_queries = [
        "If I'm building a high-risk AI system, what do I actually have to do? List the obligations.",
        "Does the EU AI Act say anything about profiling always being high-risk?",
        "What are the transparency obligations for AI-generated or synthetic content?",
    ]

    for q in eval_queries:
        base = baseline_search(vectordb, q, k=5)
        print_results("BASELINE (no filter)", q, base)

        rer = retrieve_then_rerank(vectordb, q, reranker, fetch_k=30, top_k=5)
        print_results("RERANKED (no filter)", q, rer)

        # If you want “what the Act says” behavior, also evaluate Act-only:
        base_act = baseline_search(vectordb, q, k=5, where=act_where)
        print_results("BASELINE (EU AI Act only, noisy excluded)", q, base_act)

        rer_act = retrieve_then_rerank(vectordb, q, reranker, fetch_k=60, top_k=5, where=act_where)
        print_results("RERANKED (EU AI Act only, noisy excluded)", q, rer_act)


if __name__ == "__main__":
    main()
