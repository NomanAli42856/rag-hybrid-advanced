import pytest

from rag.embedders import LSAEmbedder
from rag.pipeline import HybridRAG


def make(tmp_path, **kw):
    kw.setdefault("k", 4)
    return HybridRAG("data/docs", str(tmp_path / "idx"), LSAEmbedder(), **kw)


@pytest.mark.parametrize("q,gold", [("What are producers and consumers in Kafka?", "data_ingestion.md"),
                                    ("How do I drop duplicate rows in pandas?", "pandas.md"),
                                    ("Which approach keeps raw data and processes it after loading?", "etl_elt.md")])
def test_hybrid_retrieves_the_right_document(tmp_path, q, gold):
    hits, queries = make(tmp_path).retrieve(q)
    assert hits[0]["source"] == gold and len(queries) >= 1
    assert all("rrf" in h and "dense" in h and "bm25" in h for h in hits)


def test_modes_use_different_signals(tmp_path):
    q = "kafka producer consumer topic"
    bm = make(tmp_path, mode="bm25", expand=False).retrieve(q)[0][0]
    assert bm["bm25"] > 0 and bm["source"] == "data_ingestion.md"
    dn = make(tmp_path, mode="dense", expand=False).retrieve(q)[0][0]
    assert dn["source"] == "data_ingestion.md"


def test_out_of_scope_question_is_refused(tmp_path):
    res = make(tmp_path).answer("Who won the football world cup?")
    assert res["sources"] == [] and res["answer"].startswith("I could not find")


def test_answer_has_citations_and_provider(tmp_path):
    res = make(tmp_path).answer("What separates storage from compute in Snowflake?")
    assert res["sources"][0]["source"] == "data_warehouse_snowflake.md" and "[" in res["answer"] and res["provider"] == "extractive"


def test_reranker_is_applied_to_fused_candidates(tmp_path):
    class Fake:
        def rerank(self, query, hits, top_n):  # prefers the shortest passage, to prove it can reorder
            out = sorted(hits, key=lambda h: len(h["text"]))[:top_n]
            return [dict(h, rerank_score=1.0) for h in out]
    rag = make(tmp_path, reranker=Fake(), k=2)
    hits, _ = rag.retrieve("What is dbt?")
    assert len(hits) == 2 and "rerank_score" in hits[0] and len(hits[0]["text"]) <= len(hits[1]["text"])


def test_index_cache_roundtrip(tmp_path):
    a = make(tmp_path)
    a.build_index()
    b = make(tmp_path)
    assert b.retrieve("What is Docker?")[0][0]["source"] == "mlops_docker.md"


def test_stale_index_is_ignored_when_documents_change(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\n## Cats\nCats purr when they are happy and relaxed at home.")
    (docs / "b.md").write_text("# B\n\n## Rockets\nRockets burn fuel to reach orbit around the planet.")
    idx = str(tmp_path / "idx")
    HybridRAG(str(docs), idx, LSAEmbedder(), k=1).build_index()
    (docs / "c.md").write_text("# C\n\n## Volcanoes\nVolcanoes erupt molten lava and ash into the sky above.")
    hits, _ = HybridRAG(str(docs), idx, LSAEmbedder(), k=1).retrieve("volcano lava eruption")
    assert hits[0]["source"] == "c.md"


def test_extractive_answer_has_no_repeated_sentences():
    from rag.llm import extractive_answer
    ctx = [{"source": "x", "text": "H\nPandas drop duplicate rows with drop_duplicates always."}, {"source": "y", "text": "H\nPandas drop duplicate rows with drop_duplicates always. Other things follow here."}]
    assert extractive_answer("drop duplicate rows pandas", ctx).count("drop_duplicates always") == 1
