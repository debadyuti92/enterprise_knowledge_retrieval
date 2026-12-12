"""Cross-encoder reranker wrapper."""

from functools import lru_cache

from sentence_transformers import CrossEncoder

from kra.retrieval.pipeline import Hit


@lru_cache(maxsize=2)
def get_reranker(name: str) -> CrossEncoder:
    return CrossEncoder(name)


def rerank(name: str, query: str, hits: list[Hit]) -> list[Hit]:
    model = get_reranker(name)
    scores = model.predict([(query, h.text) for h in hits], batch_size=32, show_progress_bar=False)
    scored = [Hit(h.chunk_id, h.doc_id, float(s), h.text) for h, s in zip(hits, scores)]
    return sorted(scored, key=lambda h: h.score, reverse=True)
