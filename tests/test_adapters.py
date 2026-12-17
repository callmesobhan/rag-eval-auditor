"""Tests for RAGPipelineAdapter implementations (Pure-RAG, EvidenceTrace, Generic, OpenAI-compat)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from rageval.adapters import (
    GenericCallableAdapter,
    MockRAGAdapter,
    OpenAICompatRAGAdapter,
    RAGPipelineAdapter,
)
from rageval.adapters.base import build_adapter
from rageval.adapters.contrib import EvidenceTraceAdapter, PureRAGAdapter


def test_pure_rag_adapter_http_mode(tmp_path: Path):
    calls: list[tuple[str, str]] = []

    def fake_http(method: str, url: str, payload):
        calls.append((method, url))
        if url.endswith("/api/ingest?force=true"):
            return {"engine": {"total_chunks": 12, "total_documents": 3}, "ingest_summary": {"ok": True}}
        if url.endswith("/api/audit/blindspots"):
            return {
                "documents": [
                    {"filename": "scan.pdf", "pages": [{"page": 1, "char_count": 0, "status": "empty_or_scanned"}]}
                ]
            }
        if url.endswith("/api/chat"):
            return {
                "answer": "Spinal cord Dmax is 45 Gy [1].",
                "citations": [
                    {
                        "rank": 1,
                        "chunk_id": "c1",
                        "filename": "dosimetry.pdf",
                        "page": 2,
                        "raw_text": "Spinal cord Dmax constraint is 45 Gy.",
                        "rerank_score": 0.94,
                    }
                ],
                "counter_evidence": [{"text": "Subgroup caveat"}],
                "pipeline_metrics": {"retrieval_ms": 14.2, "generation_ms": 420.0, "generator": "medgemma-e4b"},
            }
        raise AssertionError(f"Unexpected URL: {url}")

    adapter = PureRAGAdapter(name="pure-http", base_url="http://127.0.0.1:8000", http_client=fake_http)
    assert isinstance(adapter, RAGPipelineAdapter)

    rep = adapter.ingest(tmp_path)
    assert rep.chunk_count == 12
    assert rep.document_count == 3
    assert len(rep.page_diagnostics) == 1
    assert rep.page_diagnostics[0].status == "empty_or_scanned"

    resp = adapter.query("What is spinal cord Dmax?", check_counter_evidence=True)
    assert resp.citations_used == [1]
    assert resp.retrieved_chunks[0].source == "dosimetry.pdf"
    assert resp.retrieved_chunks[0].scores["rerank_score"] == 0.94
    assert resp.counter_evidence == [{"text": "Subgroup caveat"}]
    assert resp.model_info["generator"] == "medgemma-e4b"


def test_pure_rag_citation_parser_supports_full_text_and_snippet():
    from rageval.adapters.contrib.pure_rag import _parse_pure_rag_citations

    chunks = _parse_pure_rag_citations(
        [
            {"rank": 1, "chunk_id": "c1", "filename": "a.md", "full_text": "Full chunk text 45 Gy."},
            {"rank": 2, "chunk_id": "c2", "filename": "b.md", "snippet": "Snippet text 18 Gy."},
        ]
    )
    assert chunks[0].text == "Full chunk text 45 Gy."
    assert chunks[1].text == "Snippet text 18 Gy."


def test_evidencetrace_adapter_in_process(tmp_path: Path):
    @dataclass
    class FakeSpan:
        text: str
        citation: str
        section: str = "Results"
        page: int = 3

    @dataclass
    class FakeFinding:
        finding_id: str
        doc_id: str
        span: FakeSpan
        confidence: float = 0.91

    @dataclass
    class FakeConflict:
        kind: str
        severity: str
        finding_a: str
        finding_b: str
        explanation: str

    class FakePipeline:
        def __init__(self):
            self.cfg = SimpleNamespace(retrieval=SimpleNamespace(top_k=6))

        def ingest_paths(self, paths):
            return SimpleNamespace(documents=2, findings=5, own=4, cited=1)

        def ask(self, question: str):
            f1 = FakeFinding("f1", "doc1", FakeSpan("Kidney limit is 23 Gy.", "doc1.pdf"))
            c1 = FakeConflict("contradiction", "high", "f1", "f2", "eGFR < 40 requires 18 Gy cap.")
            return SimpleNamespace(
                query=question,
                status=SimpleNamespace(value="supported"),
                summary="1 verified finding(s).",
                findings=[f1],
                conflicts=[c1],
                caveats=[],
                nearest_evidence=[],
            )

    adapter = EvidenceTraceAdapter(name="et-test", pipeline=FakePipeline())
    rep = adapter.ingest(tmp_path)
    assert rep.chunk_count == 5
    assert rep.document_count == 2

    resp = adapter.query("Kidney dose?", check_counter_evidence=True)
    assert resp.retrieved_chunks[0].chunk_id == "f1"
    assert resp.counter_evidence is not None and len(resp.counter_evidence) == 1
    assert "18 Gy" in resp.counter_evidence[0]["explanation"]


def test_generic_callable_and_openai_compat_adapters(monkeypatch, tmp_path: Path):
    callable_adapter = GenericCallableAdapter(
        "custom-fn",
        query_fn=lambda q, **kw: {
            "answer": f"Answer for {q} [1].",
            "retrieved_chunks": [
                {"rank": 1, "chunk_id": "x1", "source": "doc.md", "page": 1, "text": "Evidence text."}
            ],
        },
    )
    resp = callable_adapter.query("test?")
    assert resp.citations_used == [1]
    assert resp.retrieved_chunks[0].chunk_id == "x1"

    monkeypatch.setenv("TEST_RAG_KEY", "ephemeral-test-token")
    captured_headers: dict[str, str] = {}

    def fake_post(method, url, payload, headers):
        captured_headers.update(headers)
        return {
            "model": "custom-rag-v2",
            "choices": [{"message": {"content": "Dose is 45 Gy [1]."}}],
            "retrieved_chunks": [
                {"rank": 1, "chunk_id": "c1", "source": "a.md", "page": 1, "text": "Dose is 45 Gy."}
            ],
        }

    oa = OpenAICompatRAGAdapter(
        name="oa-rag",
        endpoint_url="http://localhost:9000/v1/chat/completions",
        api_key_env="TEST_RAG_KEY",
        http_client=fake_post,
    )
    resp2 = oa.query("Dose?")
    assert captured_headers["Authorization"] == "Bearer ephemeral-test-token"
    assert resp2.model_info["generator"] == "custom-rag-v2"

    built = build_adapter({"adapter": "mock", "name": "reg-mock"})
    assert isinstance(built, MockRAGAdapter)
