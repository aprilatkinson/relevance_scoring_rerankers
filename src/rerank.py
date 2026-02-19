from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# remove non-printable control chars
_NONPRINTABLE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


@dataclass
class RerankResult:
    doc: Document
    score: float


class CrossEncoderReranker:
    """
    Cross-encoder reranker for (query, doc) pairs.

    Notes:
    - CrossEncoder returns raw logits (can be negative). Higher = more relevant.
    - We clean text & cap length to keep scoring stable and fast.
    - We defensively handle NaN/Inf and weird output shapes.
    """

    def __init__(
        self,
        model_name: str = _MODEL_NAME,
        *,
        device: Optional[str] = None,
        max_query_chars: int = 512,
        max_doc_chars: int = 2500,
        min_doc_chars: int = 30,
        batch_size: int = 32,
        debug: bool = False,
    ):
        self.model_name = model_name
        self.max_query_chars = max_query_chars
        self.max_doc_chars = max_doc_chars
        self.min_doc_chars = min_doc_chars
        self.batch_size = batch_size
        self.debug = debug

        # If you want to pin device, pass device="cpu" or "mps" (on mac)
        ce_kwargs = {}
        if device:
            ce_kwargs["device"] = device

        # Helpful: set HF cache / tokens via env if you want:
        # export HF_HOME=...
        # export HF_TOKEN=...
        self.model = CrossEncoder(model_name, **ce_kwargs)

    def _clean(self, s: str) -> str:
        s = (s or "").replace("\u00ad", "")  # soft hyphen
        s = _NONPRINTABLE.sub(" ", s)
        s = " ".join(s.split())
        return s

    def _clip(self, s: str, max_chars: int) -> str:
        if len(s) <= max_chars:
            return s
        return s[:max_chars]

    def _to_float_list(self, scores) -> List[float]:
        """
        CrossEncoder.predict can return:
        - list[float]
        - np.ndarray shape (N,) or (N,1)
        - torch tensor (rare depending on settings)

        This normalizes to list[float].
        """
        arr = np.asarray(scores)

        # Handle scalar (single score) edge case
        if arr.ndim == 0:
            return [float(arr)]

        # Flatten (N,1) -> (N,)
        arr = arr.reshape(-1)
        return [float(x) for x in arr.tolist()]

    def rerank(
        self,
        query: str,
        docs: List[Document],
        top_k: int = 5,
        *,
        return_all: bool = False,
    ) -> List[Document]:
        """
        Rerank docs by cross-encoder score.

        - Adds metadata["rerank_score"] to every doc.
        - Returns top_k docs by default, or all if return_all=True.
        """
        if not docs:
            return []

        q = self._clip(self._clean(query), self.max_query_chars)

        pairs: List[Tuple[str, str]] = []
        kept_docs: List[Document] = []
        skipped_docs: List[Document] = []

        # Build pairs only for docs with meaningful text
        for d in docs:
            txt = self._clean(d.page_content)
            if len(txt) < self.min_doc_chars:
                skipped_docs.append(d)
                continue
            txt = self._clip(txt, self.max_doc_chars)
            pairs.append((q, txt))
            kept_docs.append(d)

        # If everything was skipped, just return original order with low scores
        if not kept_docs:
            for d in docs:
                d.metadata["rerank_score"] = -1000.0
            return docs[:top_k] if not return_all else docs

        # Predict relevance scores
        scores_raw = self.model.predict(pairs, batch_size=self.batch_size)

        # Debug print
        if self.debug:
            try:
                preview = np.asarray(scores_raw).reshape(-1)[:10]
                print("DEBUG rerank raw scores (first 10):", preview)
            except Exception:
                print("DEBUG rerank raw scores: (unable to preview)")

        scores = self._to_float_list(scores_raw)

        # Safety: align lengths
        n = min(len(kept_docs), len(scores))
        if n == 0:
            # Something is very wrong; assign low scores and return
            for d in docs:
                d.metadata["rerank_score"] = -1000.0
            return docs[:top_k] if not return_all else docs

        # Assign scores to kept docs
        for d, s in zip(kept_docs[:n], scores[:n]):
            fs = float(s)
            if not math.isfinite(fs):
                fs = -999.0
            d.metadata["rerank_score"] = fs

        # Any kept docs beyond returned scores (shouldn't happen, but just in case)
        for d in kept_docs[n:]:
            d.metadata["rerank_score"] = -999.0

        # Any skipped docs get a very low score but still exist
        for d in skipped_docs:
            d.metadata["rerank_score"] = -1000.0

        reranked = sorted(
            docs,
            key=lambda d: float(d.metadata.get("rerank_score", -1000.0)),
            reverse=True,
        )
        return reranked if return_all else reranked[:top_k]


# Optional: quick CLI-style sanity test
if __name__ == "__main__":
    rr = CrossEncoderReranker(debug=True)
    query = "What does the EU AI Act say about high-risk AI system obligations?"
    docs = [
        Document(page_content="High-risk AI systems are subject to stringent regulatory requirements to ensure safety and compliance."),
        Document(page_content="This is about cooking pots and pans."),
        Document(page_content=""),
    ]
    out = rr.rerank(query, docs, top_k=3, return_all=True)
    for i, d in enumerate(out, 1):
        print(i, d.metadata.get("rerank_score"), d.page_content[:80].replace("\n", " "))
