"""Structure-aware chunking for markdown / plain text.

Instead of cutting every N characters, the text is split at headings first, then at sentences. Each chunk
keeps a contextual header ("Document title > Section") that is also embedded and searched, which helps
the retriever when a passage on its own never mentions the topic name.
"""
import re


def split_sections(text: str):
    """Return [(section_title, body)] using markdown headings. Text before the first '##' is 'Overview'."""
    sections, current, buf = [], "Overview", []
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            if m.group(1) == "#":  # document title line, not a section
                continue
            body = " ".join(" ".join(buf).split())
            if body:
                sections.append((current, body))
            current, buf = m.group(2).strip(), []
        else:
            buf.append(line)
    body = " ".join(" ".join(buf).split())
    if body:
        sections.append((current, body))
    return sections


def pack_sentences(body: str, max_chars: int = 700):
    """Pack whole sentences into windows of at most max_chars; the last sentence of a window is repeated in the next one."""
    sentences = re.split(r"(?<=[.!?])\s+", body)
    windows, cur = [], []
    for s in sentences:
        if cur and len(" ".join(cur + [s])) > max_chars:
            windows.append(" ".join(cur))
            cur = cur[-1:]  # one-sentence overlap
        cur.append(s)
    if cur:
        windows.append(" ".join(cur))
    return windows


def chunk_documents(docs, max_chars: int = 700):
    chunks = []
    for doc in docs:
        n = 0
        for section, body in split_sections(doc["text"]) or [("Overview", " ".join(doc["text"].split()))]:
            for piece in pack_sentences(body, max_chars):
                header = f"{doc['title']} > {section}"
                chunks.append({"chunk_id": f"{doc['doc_id']}#{n}", "doc_id": doc["doc_id"], "title": doc["title"], "section": section,
                               "body": piece, "text": f"{header}\n{piece}"})
                n += 1
    return chunks
