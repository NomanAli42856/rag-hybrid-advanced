import argparse
import json
import sys,os
from pathlib import Path

def load_env_file(path=None):
    path = Path(path) if path else Path(__file__).resolve().parent / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)
            
load_env_file()

from rag.embedders import get_embedder
from rag.pipeline import HybridRAG
from rag.rerank import get_reranker


def show(r):
    print(f"\nQuestion: {r['question']}")
    print("Search queries used:", " | ".join(r["queries"]))
    print("\nAnswer:", r["answer"], "\n")
    if not r["sources"]:
        print("No passage passed the relevance check.")
        return
    print("Retrieved context (after fusion):")
    for s in r["sources"]:
        print(f"  [{s['rank']}] {s['source']} > {s['section']:<22} rrf={s['rrf']:.4f} dense={s['dense']:.2f} bm25={s['bm25']:.1f}")


def main():
    p = argparse.ArgumentParser(description="Advanced hybrid RAG (BM25 + dense + RRF)")
    p.add_argument("command", choices=["index", "ask", "chat"])
    p.add_argument("question", nargs="?")
    p.add_argument("--docs", default="data/docs")
    p.add_argument("--index", default="index")
    p.add_argument("--embedder", choices=["sbert", "lsa"])
    p.add_argument("--provider", choices=["extractive", "ollama", "openai"])
    p.add_argument("--model")
    p.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    p.add_argument("--rerank", choices=["none", "cross-encoder"], default="none")
    p.add_argument("--no-expand", action="store_true", help="disable query expansion")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()

    rag = HybridRAG(a.docs, a.index, get_embedder(a.embedder), a.k, mode=a.mode, reranker=get_reranker(a.rerank), expand=not a.no_expand)
    if a.command == "index":
        print("Indexed:", rag.build_index())
    elif a.command == "ask":
        if not a.question:
            p.error("the 'ask' command needs a question")
        r = rag.answer(a.question, a.provider, a.model)
        print(json.dumps(r, indent=2)) if a.json else show(r)
    else:
        print("Type a question (or 'exit').")
        while True:
            q = input("\n> ").strip()
            if q.lower() in {"exit", "quit", ""}:
                break
            show(rag.answer(q, a.provider, a.model))


if __name__ == "__main__":
    try:
        main()
    except (ImportError, RuntimeError, FileNotFoundError, ValueError) as exc:
        sys.exit(f"Error: {exc}")
