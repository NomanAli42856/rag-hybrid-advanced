"""Optional second-stage reranking with a cross-encoder (reads query and passage together, so it is more precise than the first stage)."""
import os


class CrossEncoderReranker:
    def __init__(self, model_name=None):
        self.model_name = model_name or os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ImportError("Reranking needs `pip install sentence-transformers`. Run without --rerank to skip it.") from exc
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query, hits, top_n):
        """hits = list of dicts with a 'text' field. Returns the top_n hits sorted by cross-encoder score."""
        scores = self._load().predict([(query, h["text"]) for h in hits])
        ranked = sorted(zip(hits, scores), key=lambda t: -float(t[1]))[:top_n]
        out = []
        for h, s in ranked:
            h = dict(h)
            h["rerank_score"] = float(s)
            out.append(h)
        return out


def get_reranker(name):
    if not name or name == "none":
        return None
    if name == "cross-encoder":
        return CrossEncoderReranker()
    raise ValueError("Unknown reranker. Use 'none' or 'cross-encoder'.")
