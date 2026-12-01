# Advanced Hybrid RAG: BM25 + Dense Retrieval with Rank Fusion

An **advanced RAG pipeline** that fixes the main weaknesses of naive RAG: structure-aware chunking, **hybrid retrieval** (keyword BM25 + dense embeddings) merged with
**Reciprocal Rank Fusion**, **query expansion**, optional **cross-encoder reranking**, citations with section names, and a **"not in the documents" check**.

This is **Approach 2 of 2** for the "RAG and Power BI" assignment. Approach 1 (naive dense RAG) is in the separate repository `rag-naive-dense`.

## Approach

```
INDEXING (once)
 data/docs/*.md|txt|pdf --loader--> documents --chunking.py--> chunks split at HEADINGS then SENTENCES (max 700 chars, 1-sentence overlap),
                                                                 each prefixed with a contextual header "Title > Section"
                                    chunks --> dense vectors (embedders.py -> index/)     chunks --> BM25 index (bm25.py, Porter stemming)

QUERY
 question --> query expansion (LLM rewrites, or keyword version when no LLM) --> queries
   for every query:  dense top-20  +  BM25 top-20
                          \______________  ______________/
                                         v
                  Reciprocal Rank Fusion  (score = sum 1 / (60 + rank))
                                         v
              relevance check: nothing similar enough?  --> "I could not find this in the documents."
                                         v
                (optional) cross-encoder reranker --> top-k
                                         v
        numbered context with Title > Section --> LLM (or extractive) --> answer with [n] citations
```

| Stage | What is different from naive RAG | File |
|---|---|---|
| Chunking | Splits at markdown headings and sentence boundaries, adds a `Title > Section` header to every chunk | `rag/chunking.py` |
| Retrieval | **Hybrid**: dense (meaning) + BM25 (exact words) | `rag/pipeline.py`, `rag/bm25.py` |
| Fusion | Reciprocal Rank Fusion merges the ranked lists without comparing incompatible scores | `rag/fusion.py` |
| Query expansion | LLM writes alternative queries (multi-query); offline fallback adds a keyword-only query | `rag/llm.py` |
| Reranking | Optional `cross-encoder/ms-marco-MiniLM-L-6-v2` rescoring of the fused candidates (`--rerank cross-encoder`) | `rag/rerank.py` |
| Safety | Refuses when neither the dense score nor the BM25 score passes a threshold (`min_dense`, `min_bm25`) | `rag/pipeline.py` |
| Output | Shows which signal found each passage: `rrf`, `dense`, `bm25` | `main.py` |

**Document collection:** `data/docs/` holds 14 short, original study notes. Replace them with your own `.md`, `.txt` or `.pdf` files and run `python main.py index`.

## Setup

Requires Python 3.9 or newer.

```bash
git clone <this-repo-url>
cd rag-hybrid-advanced
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`sentence-transformers` (PyTorch) is needed for the default `sbert` embedder and for reranking, and downloads models on first use (~90 MB embedder, ~90 MB reranker).
For a quick offline run add `--embedder lsa` to the commands below (or `export EMBEDDER=lsa`); BM25 and fusion work without any download.

## Run

```bash
python main.py index
python main.py ask "What are producers and consumers in Kafka?"
python main.py ask "What is dbt?" --mode bm25            # keyword search only
python main.py ask "What is dbt?" --mode dense           # embedding search only
python main.py ask "What is dbt?" --rerank cross-encoder # add the reranker
python main.py ask "What is dbt?" --no-expand            # disable query expansion
python main.py chat
python evaluate.py                                       # compares dense / BM25 / hybrid / hybrid+expansion
python -m pytest -q                                      # unit tests
```

## Choosing the answer generator

| `--provider` | What it does | Needs |
|---|---|---|
| `extractive` (default) | **No LLM.** Returns the best matching sentences from the retrieved chunks, with `[n]` citations. Good for checking retrieval offline. | nothing |
| `ollama` | A local open-weight model through [Ollama](https://ollama.com). | `ollama pull llama3.2`, Ollama running on `localhost:11434` |
| `openai` | Any OpenAI-compatible chat API (OpenAI, Groq, Together, LM Studio, vLLM...). | `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`) |

```bash
# local model (free)
ollama pull llama3.2
python main.py ask "What is dbt?" --provider ollama --model llama3.2

# hosted API
export OPENAI_API_KEY=sk-...                  # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."
python main.py ask "What is dbt?" --provider openai --model gpt-4o-mini
```

The prompt tells the model to use **only** the numbered context and to say it could not find the answer otherwise.

With a real LLM, `--provider ollama|openai` also enables **multi-query expansion** (the model proposes up to three alternative search queries).

## Example output

Offline run (`--embedder lsa`, extractive answer), copied from a real run. Note that `bm25` and `dense` scores show *why* each passage was picked:

```text
Question: What are producers and consumers in Kafka?
Search queries used: What are producers and consumers in Kafka? | producers consumers kafka

Answer: (extractive mode, no LLM) A producer publishes messages to a topic, and a consumer subscribes to the topic and reads the messages. [1] Apache Kafka is a distributed event streaming platform for real-time data. [1] Topics are split into partitions so that many consumers can read in parallel, and brokers are the servers that store the messages. [1] 

Retrieved context (after fusion):
  [1] data_ingestion.md > Kafka                  rrf=0.0656 dense=0.90 bm25=10.9
  [2] data_ingestion.md > Overview               rrf=0.0645 dense=0.52 bm25=3.5
  [3] data_ingestion.md > Airbyte                rrf=0.0630 dense=0.29 bm25=2.5
  [4] transformer_attention.md > Self-attention         rrf=0.0584 dense=0.00 bm25=2.5
```

A question outside the collection is refused instead of answered with unrelated text:

```text
Question: Who won the football world cup?
Search queries used: Who won the football world cup? | won football world cup

Answer: I could not find this in the documents. 

No passage passed the relevance check.
```

## Evaluation

`evaluate.py` compares four retrieval settings on the same 24 questions (document-level hit@4 and MRR).

```text
embedder=lsa k=4 questions=24
configuration                  hit@k     MRR
dense only                      0.96    0.96
BM25 only                       1.00    0.98
hybrid (RRF)                    0.96    0.96
hybrid + query expansion        0.96    0.96
```

Honest reading: on this **small, clean, 14-document collection** all settings are within one question of each other, so these numbers do **not** prove hybrid is better; they
show the pipeline works. The offline `lsa` embedder was used because model downloads were not possible where this was written. Hybrid retrieval pays off on larger,
messier collections that mix exact terms (names, codes) with paraphrased questions, so re-run `python evaluate.py` with `sbert` and your own documents and questions.

## What was tested

* `python -m pytest -q` (19 tests): structure-aware chunking, BM25 with stemming, Reciprocal Rank Fusion (exact values), hybrid retrieval of the right document, refusal of
  out-of-scope questions, reranker integration (with a fake reranker), stale-index handling, and the Ollama and OpenAI-compatible clients plus query-expansion parsing against a
  **local mock HTTP server**.
* Not run where this code was written: the real `sentence-transformers` embedder and cross-encoder (no internet) and real Ollama/OpenAI endpoints. Run the commands above once on
  your machine and check the answers look sensible. If `--rerank cross-encoder` fails, check your internet access and the `sentence-transformers` installation.

## Limitations

* The refusal thresholds (`min_dense=0.10`, `min_bm25=1.0`) were set for the small demo collection and the offline embedder; tune them for your data.
* Query expansion with an LLM adds one extra model call per question.
* Reranking improves precision but adds latency and a model download.
* Retrieval is evaluated at document level only; answer quality (faithfulness) should be judged by reading answers or with a tool such as RAGAS.

## Project structure

```
rag-hybrid-advanced/
  main.py              command line (index / ask / chat)
  evaluate.py          dense vs BM25 vs hybrid comparison
  rag/                 loader, chunking, bm25, fusion, rerank, embedders, vectorstore, llm, pipeline
  data/docs/           the document collection
  data/eval_questions.json
  tests/
  requirements.txt
```
