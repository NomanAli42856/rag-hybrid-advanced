"""Answer generation and query expansion.

Providers (``--provider`` or LLM_PROVIDER): ``extractive`` (default, no LLM, offline), ``ollama`` (local model) and
``openai`` (any OpenAI-compatible endpoint: set OPENAI_API_KEY and optionally OPENAI_BASE_URL).
"""
import os
import re

import requests

from .bm25 import STOP, tokenize

ANSWER_SYSTEM = ("You are a careful teaching assistant. Answer the question using ONLY the numbered context passages. "
                 "Cite the passages you used like [1] or [2]. If the context does not contain the answer, say "
                 "'I could not find this in the documents.' Keep the answer short and clear.")
EXPAND_SYSTEM = "You rewrite search queries. Reply with only the rewritten queries, one per line, no numbering, no explanation."
NOT_FOUND = "I could not find this in the documents."


def words(text):
    """Stemmed keywords (shared with BM25) so 'producers' matches 'producer'."""
    return tokenize(text)


def build_prompt(question, contexts):
    blocks = [f"[{i}] (source: {c['source']} > {c.get('section', '')})\n{c['text']}" for i, c in enumerate(contexts, 1)]
    return "Context:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


def extractive_answer(question, contexts, max_sentences=3):
    q = set(words(question))
    scored = []
    for rank, c in enumerate(contexts, 1):
        body = c["text"].split("\n", 1)[-1]  # drop the contextual header line
        for sent in re.split(r"(?<=[.!?])\s+", body):
            overlap = len(q & set(words(sent)))
            if overlap and len(sent.split()) >= 5:
                scored.append((overlap - 0.05 * rank, rank, sent.strip()))
    if not scored:
        return NOT_FOUND
    best = []
    for item in sorted(scored, key=lambda t: -t[0]):  # skip sentences already covered (chunks overlap)
        norm = " ".join(item[2].lower().split())
        if any(norm in b or b in norm for b in (" ".join(x[2].lower().split()) for x in best)):
            continue
        best.append(item)
        if len(best) == max_sentences:
            break
    return "(extractive mode, no LLM) " + " ".join(f"{s} [{r}]" for _, r, s in best)


def _post(url, payload, headers=None, timeout=120):
    try:
        resp = requests.post(url, json=payload, headers=headers or {}, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"LLM request to {url} failed: {exc}") from exc


def chat(system, user, provider, model=None):
    """One chat completion with the chosen provider (not used for 'extractive')."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if provider == "ollama":
        base = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        return _post(f"{base}/api/chat", {"model": model or os.getenv("LLM_MODEL", "llama3.2"), "stream": False, "messages": msgs})["message"]["content"].strip()
    if provider == "openai":
        key = os.getenv("OPENAI_API_KEY", "")
        base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        if not key and "api.openai.com" in base:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        data = _post(f"{base}/chat/completions", {"model": model or os.getenv("LLM_MODEL", "gpt-4o-mini"), "temperature": 0.1, "messages": msgs},
                     {"Authorization": f"Bearer {key}"})
        return data["choices"][0]["message"]["content"].strip()
    raise ValueError(f"Unknown provider '{provider}'. Use extractive, ollama or openai.")


def resolve(provider):
    return (provider or os.getenv("LLM_PROVIDER", "extractive")).lower()


def generate(question, contexts, provider=None, model=None):
    provider = resolve(provider)
    if provider == "extractive":
        return extractive_answer(question, contexts)
    return chat(ANSWER_SYSTEM, build_prompt(question, contexts), provider, model)


def expand_query(question, provider=None, model=None, n=3):
    """Return [original, alternative phrasings...]. With an LLM: n rewrites. Without: a keyword-only version."""
    provider = resolve(provider)
    queries = [question]
    if provider == "extractive":
        kw = " ".join(w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in STOP and len(w) > 1)
        if kw and kw != question.lower():
            queries.append(kw)
        return queries
    reply = chat(EXPAND_SYSTEM, f"Write {n} different search queries for: {question}", provider, model)
    for line in reply.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if line and line.lower() not in {q.lower() for q in queries}:
            queries.append(line)
    return queries[: n + 1]
