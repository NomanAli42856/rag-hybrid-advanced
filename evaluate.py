"""Compare dense-only, BM25-only and hybrid retrieval (with and without query expansion) on data/eval_questions.json."""
import argparse
import json

from rag.embedders import get_embedder
from rag.pipeline import HybridRAG


def score(rag, questions, k):
    hits = rr = 0
    for item in questions:
        docs = []
        for h in rag.retrieve(item["question"])[0]:
            if h["source"] not in docs:
                docs.append(h["source"])
        if item["gold_doc"] in docs[:k]:
            hits += 1
            rr += 1.0 / (docs.index(item["gold_doc"]) + 1)
    n = len(questions)
    return hits / n, rr / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--embedder", choices=["sbert", "lsa"])
    p.add_argument("--k", type=int, default=4)
    a = p.parse_args()
    questions = json.load(open("data/eval_questions.json", encoding="utf-8"))
    emb = get_embedder(a.embedder)
    print(f"embedder={emb.name} k={a.k} questions={len(questions)}")
    print(f"{'configuration':<28}{'hit@k':>8}{'MRR':>8}")
    for name, mode, expand in [("dense only", "dense", False), ("BM25 only", "bm25", False), ("hybrid (RRF)", "hybrid", False), ("hybrid + query expansion", "hybrid", True)]:
        rag = HybridRAG(embedder=get_embedder(a.embedder), k=a.k, mode=mode, expand=expand, min_dense=-1, min_bm25=-1)
        rag.build_index(save=False)
        h, m = score(rag, questions, a.k)
        print(f"{name:<28}{h:>8.2f}{m:>8.2f}")


if __name__ == "__main__":
    main()
