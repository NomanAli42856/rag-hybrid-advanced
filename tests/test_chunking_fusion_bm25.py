from rag.bm25 import BM25Index, tokenize
from rag.chunking import chunk_documents, pack_sentences, split_sections
from rag.fusion import reciprocal_rank_fusion

DOC = {"doc_id": "x.md", "title": "Tool X", "text": "# Tool X\n\nIntro sentence here for the overview.\n\n## Alpha\nAlpha is first. It does alpha things.\n\n## Beta\nBeta is second."}


def test_sections_follow_headings():
    secs = split_sections(DOC["text"])
    assert [s for s, _ in secs] == ["Overview", "Alpha", "Beta"]


def test_chunks_have_contextual_header_and_metadata():
    chunks = chunk_documents([DOC])
    assert chunks[1]["section"] == "Alpha" and chunks[1]["text"].startswith("Tool X > Alpha\n")
    assert chunks[1]["chunk_id"] == "x.md#1"


def test_long_sections_are_split_on_sentence_boundaries_with_overlap():
    body = " ".join(f"Sentence number {i} is here." for i in range(40))
    windows = pack_sentences(body, 200)
    assert len(windows) > 3 and all(len(w) <= 260 for w in windows)
    assert windows[0].split(". ")[-1] in windows[1]  # last sentence repeated


def test_rrf_rewards_agreement_between_lists():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60))
    assert fused["a"] == fused["b"] > fused["c"] and fused["c"] == fused["d"]
    assert reciprocal_rank_fusion([["x"]])[0][1] == 1 / 61


def test_bm25_finds_exact_terms_and_stems():
    chunks = [{"text": "Kafka producers publish messages"}, {"text": "Snowflake stores tables"}, {"text": "Pandas reads csv files"}]
    idx = BM25Index(chunks)
    assert idx.search("kafka producer", 1)[0][0] == 0
    assert tokenize("Duplicates and duplicate") == tokenize("duplicate duplicates")
