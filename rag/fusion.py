"""Reciprocal Rank Fusion (Cormack et al., 2009): merge several ranked lists without comparing their scores."""


def reciprocal_rank_fusion(rankings, k: int = 60):
    """rankings = list of lists of ids ordered best-first. Returns [(id, fused_score)] best-first.

    score(id) = sum over lists of 1 / (k + rank), rank starting at 1. An item that is high in several lists wins,
    which is why BM25 (keywords) and dense (meaning) complement each other.
    """
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
