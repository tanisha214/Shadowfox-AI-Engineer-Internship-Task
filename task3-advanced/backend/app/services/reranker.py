import logging

from flashrank import Ranker, RerankRequest

log = logging.getLogger(__name__)
_ranker: Ranker | None = None


def _get_ranker() -> Ranker:
    global _ranker
    if _ranker is None:
        _ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="/tmp/flashrank")
    return _ranker


def rerank(query: str, candidates: list[dict], top_n: int) -> list[dict]:
    """Re-score candidates with a cross-encoder; fall back to FAISS order on failure."""
    if not candidates:
        return []
    try:
        passages = [{"id": i, "text": c["content"]} for i, c in enumerate(candidates)]
        ranked = _get_ranker().rerank(RerankRequest(query=query, passages=passages))
        return [{**candidates[r["id"]], "score": float(r["score"])} for r in ranked[:top_n]]
    except Exception as e:  # reranker is an enhancement, never a hard dependency
        log.warning("Reranker failed (%s); using vector-search order", e)
        return candidates[:top_n]
