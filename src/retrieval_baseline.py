from __future__ import annotations

from typing import Optional, Dict, Any, List

from langchain_core.documents import Document


def baseline_search(
    vectordb,
    query: str,
    k: int = 5,
    where: Optional[Dict[str, Any]] = None,
) -> List[Document]:
    """
    Baseline: pure vector similarity search.
    `where` is optional metadata filter (Chroma style).
    """
    if where:
        return vectordb.similarity_search(query, k=k, filter=where)
    return vectordb.similarity_search(query, k=k)


def print_results(title: str, query: str, docs: List[Document]) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("QUERY:", query)
    print("-" * 80)

    for i, d in enumerate(docs, start=1):
        meta = d.metadata or {}

        score = meta.get("rerank_score")
        if isinstance(score, (int, float)):
            score_str = f"{float(score):.4f}"
        else:
            score_str = "None"

        print(
            f"\n#{i} score={score_str} "
            f"source_type={meta.get('source_type')} "
            f"file={meta.get('source_file')} "
            f"page={meta.get('page')}"
        )

        snippet = (d.page_content or "")[:350].replace("\n", " ")
        print("text:", snippet, "...")


def retrieve_then_rerank(
    vectordb,
    query: str,
    reranker,
    fetch_k: int = 25,
    top_k: int = 5,
    where: Optional[Dict[str, Any]] = None,
) -> List[Document]:
    """
    Two-stage retrieval:
      A) Recall: vector similarity search with a larger `fetch_k`
      B) Precision: rerank down to `top_k`
    """
    # Stage A: broad recall
    candidates = baseline_search(vectordb, query, k=fetch_k, where=where)

    # Stage B: precision
    return reranker.rerank(query, candidates, top_k=top_k)
