"""Advanced RAG: expand query -> BM25 + dense retrieval -> Reciprocal Rank Fusion -> optional rerank -> abstain check -> generate."""
from .bm25 import BM25Index
from .chunking import chunk_documents
from .embedders import get_embedder
from .fusion import reciprocal_rank_fusion
from .llm import NOT_FOUND, expand_query, generate, resolve
from .loader import fingerprint, load_documents
from .vectorstore import VectorStore


class HybridRAG:
    def __init__(self, docs_dir="data/docs", index_dir="index", embedder=None, k=4, candidates=20, rrf_k=60, mode="hybrid",
                 reranker=None, expand=True, min_dense=0.10, min_bm25=1.0, max_chars=700):
        assert mode in {"dense", "bm25", "hybrid"}
        self.docs_dir, self.index_dir = docs_dir, index_dir
        self.embedder = embedder if embedder is not None else get_embedder()
        self.k, self.candidates, self.rrf_k, self.mode = k, candidates, rrf_k, mode
        self.reranker, self.expand = reranker, expand
        self.min_dense, self.min_bm25, self.max_chars = min_dense, min_bm25, max_chars
        self.store = self.bm25 = None

    # ---- indexing phase -------------------------------------------------
    def build_index(self, save=True):
        docs = load_documents(self.docs_dir)
        chunks = chunk_documents(docs, self.max_chars)
        self.store = VectorStore(self.embedder).build(chunks)
        self.bm25 = BM25Index(chunks)
        self._docs = docs
        if save:
            self.store.save(self.index_dir, fingerprint(docs, self.max_chars))
        return {"documents": len(docs), "chunks": len(chunks), "embedder": self.embedder.name}

    def _ready(self):
        if self.store is None:
            self.build_index(save=False)  # BM25 is rebuilt in memory (it is instant); embeddings are cached by `index`
            if VectorStore.exists(self.index_dir):
                try:
                    cached = VectorStore.load(self.index_dir, self.embedder, fingerprint(self._docs, self.max_chars))
                    if [c["chunk_id"] for c in cached.chunks] == [c["chunk_id"] for c in self.store.chunks]:
                        self.store = cached
                except ValueError:
                    pass

    # ---- query phase ----------------------------------------------------
    def retrieve(self, question, provider=None, model=None):
        """Return (hits, queries). Empty hits means the question is probably outside the documents."""
        self._ready()
        queries = expand_query(question, provider, model) if self.expand else [question]
        n = len(self.store.chunks)
        dense_best, bm25_best = [0.0] * n, [0.0] * n
        dense_best = [-1.0] * n
        rankings = []
        for q in queries:
            if self.mode in {"dense", "hybrid"}:
                qv = self.embedder.encode([q])[0]
                sims = self.store.matrix @ qv
                dense_best = [max(a, float(b)) for a, b in zip(dense_best, sims)]
                rankings.append(sorted(range(n), key=lambda i: -sims[i])[: self.candidates])
            if self.mode in {"bm25", "hybrid"}:
                sc = self.bm25.scores(q)
                bm25_best = [max(a, float(b)) for a, b in zip(bm25_best, sc)]
                rankings.append([i for i, s in sorted(enumerate(sc), key=lambda t: -t[1])[: self.candidates] if s > 0])
        fused = reciprocal_rank_fusion(rankings, self.rrf_k)[: self.candidates]
        hits = []
        for idx, score in fused:
            c = self.store.chunks[idx]
            hits.append({"source": c["doc_id"], "section": c["section"], "chunk_id": c["chunk_id"], "text": c["text"],
                         "rrf": score, "dense": dense_best[idx], "bm25": bm25_best[idx]})
        # relevance check on the first-stage candidates (before reranking): is anything in the documents related at all?
        top_dense = max((h["dense"] for h in hits[: self.k]), default=-1.0)
        top_bm25 = max((h["bm25"] for h in hits[: self.k]), default=0.0)
        if not hits or (top_dense < self.min_dense and top_bm25 < self.min_bm25):
            return [], queries
        if self.reranker:
            hits = self.reranker.rerank(question, hits, self.k)
        hits = hits[: self.k]
        for i, h in enumerate(hits, 1):
            h["rank"] = i
        return hits, queries

    def answer(self, question, provider=None, model=None):
        hits, queries = self.retrieve(question, provider, model)
        text = generate(question, hits, provider, model) if hits else NOT_FOUND
        return {"question": question, "queries": queries, "answer": text, "sources": hits, "provider": resolve(provider)}
