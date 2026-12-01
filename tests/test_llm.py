import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from rag import llm

CTX = [{"source": "dbt.md", "section": "Overview", "text": "dbt > Overview\ndbt transforms data inside the warehouse with SQL models."}]
SEEN = {}
REPLY = {"text": " ok [1] "}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.update(path=self.path, body=body, auth=self.headers.get("Authorization"))
        out = {"message": {"content": REPLY["text"]}} if self.path.endswith("/api/chat") else {"choices": [{"message": {"content": REPLY["text"]}}]}
        data = json.dumps(out).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture()
def server(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    monkeypatch.setenv("OLLAMA_URL", url)
    monkeypatch.setenv("OPENAI_BASE_URL", url + "/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    REPLY["text"] = " ok [1] "
    yield url
    srv.shutdown()


def test_generate_with_each_provider(server):
    assert llm.generate("What is dbt?", CTX, "ollama", "tiny") == "ok [1]"
    assert SEEN["path"] == "/api/chat" and "(source: dbt.md > Overview)" in SEEN["body"]["messages"][1]["content"]
    assert llm.generate("What is dbt?", CTX, "openai", "m") == "ok [1]"
    assert SEEN["path"] == "/v1/chat/completions" and SEEN["auth"] == "Bearer sk-test"


def test_query_expansion_parses_llm_lines(server):
    REPLY["text"] = "1. what does dbt do\n- dbt model purpose\n\nWhat is dbt?\nsql transformations in warehouse"
    qs = llm.expand_query("What is dbt?", "ollama", n=3)
    assert qs[0] == "What is dbt?" and "what does dbt do" in qs and len(qs) == 4
    assert qs.count("What is dbt?") == 1  # duplicates removed


def test_expansion_without_llm_adds_keyword_query():
    assert llm.expand_query("What is the difference between ETL and ELT?", "extractive") == ["What is the difference between ETL and ELT?", "difference between etl elt"]


def test_extractive_and_errors(monkeypatch):
    assert "[1]" in llm.generate("What does dbt transform?", CTX, "extractive")
    assert llm.generate("zebra", CTX, "extractive") == llm.NOT_FOUND
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        llm.generate("q", CTX, "openai")
