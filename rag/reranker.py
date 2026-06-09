"""
rag/reranker.py
Cross-encoder reranker for re-scoring retrieved documents.

Advanced RAG Concept: Two-Stage Retrieval
Stage 1 — Bi-encoder (FAISS / BM25): Query and document are encoded *independently*,
then compared via dot product or cosine similarity. Fast because document embeddings
are pre-computed and cached. But accuracy suffers because query and document never
"see" each other during encoding — subtle relevance signals are lost.

Stage 2 — Cross-encoder (this file): Query and document are *concatenated* and fed
through a transformer as a single input. The model attends across both simultaneously,
capturing fine-grained query-document interactions. Much more accurate, but O(n) per
candidate at inference — only feasible on a small shortlist (top 5-10) from stage 1.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2 is a 22M-param model trained on MS MARCO
passage ranking. Lightweight enough for real-time reranking without GPU.
"""

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

_model: CrossEncoder | None = None


def _get_model() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _model


def rerank(query: str, docs: list[Document], top_n: int = 3) -> list[Document]:
    if not docs:
        return []

    model = _get_model()
    pairs = [[query, doc.page_content] for doc in docs]
    scores = model.predict(pairs)

    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in ranked[:top_n]]
