"""Adapter for `evidencetrace-rag` (`EvidencePipeline`)."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from rageval.adapters.base import extract_citation_indices, register_adapter
from rageval.schemas import ADAPTER_PROTOCOL_VERSION, IngestReport, RAGResponse, RetrievedChunk


@register_adapter("evidencetrace")
class EvidenceTraceAdapter:
    """Connects to `evidencetrace-rag`'s `EvidencePipeline` without coupling dependencies."""

    protocol_version = ADAPTER_PROTOCOL_VERSION

    def __init__(
        self,
        name: str = "evidencetrace-rag",
        *,
        pipeline: Any | None = None,
        repo_path: str | Path | None = None,
        workspace_dir: str | Path | None = None,
        backend: str = "lexical",
    ) -> None:
        self.name = name
        self._pipeline = pipeline
        self._repo_path = Path(repo_path) if repo_path else None
        self._workspace_dir = Path(workspace_dir) if workspace_dir else None
        self._backend = backend

    def _ensure_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        if self._repo_path:
            src_dir = self._repo_path / "src"
            target = str(src_dir if src_dir.exists() else self._repo_path)
            if target not in sys.path:
                sys.path.insert(0, target)
        from evidencetrace.config import Config  # type: ignore[import-not-found]
        from evidencetrace.pipeline import EvidencePipeline  # type: ignore[import-not-found]

        ws_dir = self._workspace_dir or Path(tempfile.mkdtemp(prefix="rageval_et_"))
        cfg = Config()
        cfg.retrieval.backend = self._backend
        self._pipeline = EvidencePipeline(ws_dir, cfg)
        return self._pipeline

    def ingest(self, corpus_dir: Path) -> IngestReport:
        t0 = time.perf_counter()
        pipeline = self._ensure_pipeline()
        report = pipeline.ingest_paths([Path(corpus_dir)])
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IngestReport(
            chunk_count=int(getattr(report, "findings", 0)),
            indexing_latency_ms=elapsed_ms,
            document_count=int(getattr(report, "documents", 0)),
            extra={
                "own_findings": int(getattr(report, "own", 0)),
                "cited_findings": int(getattr(report, "cited", 0)),
            },
        )

    def query(
        self,
        question: str,
        *,
        style: str = "standard",
        length: str = "balanced",
        top_k: int = 6,
        check_counter_evidence: bool = False,
    ) -> RAGResponse:
        del style, length  # EvidenceTrace assembles deterministic evidence summaries
        t0 = time.perf_counter()
        pipeline = self._ensure_pipeline()
        if hasattr(pipeline, "cfg") and hasattr(pipeline.cfg, "retrieval"):
            pipeline.cfg.retrieval.top_k = top_k
        ans = pipeline.ask(question)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        answer_text = self._render_answer_text(ans)
        findings = list(getattr(ans, "findings", None) or [])
        if not findings:
            findings = list(getattr(ans, "nearest_evidence", None) or [])

        chunks: list[RetrievedChunk] = []
        for rank, finding in enumerate(findings, start=1):
            span = getattr(finding, "span", None)
            text = str(getattr(span, "text", "") or getattr(finding, "text", ""))
            source = str(
                getattr(span, "citation", None)
                or getattr(finding, "doc_id", None)
                or "unknown"
            )
            chunks.append(
                RetrievedChunk(
                    rank=rank,
                    chunk_id=str(getattr(finding, "finding_id", f"finding_{rank}")),
                    source=source,
                    page=getattr(span, "page", None),
                    text=text,
                    scores={"confidence": float(getattr(finding, "confidence", 0.0))},
                )
            )

        conflicts = list(getattr(ans, "conflicts", None) or [])
        counter_evidence: list[dict[str, Any]] | None = None
        if check_counter_evidence or conflicts:
            counter_evidence = [
                {
                    "kind": str(getattr(getattr(c, "kind", None), "value", getattr(c, "kind", "conflict"))),
                    "severity": str(getattr(c, "severity", "medium")),
                    "finding_a": str(getattr(c, "finding_a", "")),
                    "finding_b": str(getattr(c, "finding_b", "")),
                    "explanation": str(getattr(c, "explanation", "")),
                    "text": str(getattr(c, "explanation", "")),
                }
                for c in conflicts
            ]

        status_obj = getattr(ans, "status", "unknown")
        status_val = getattr(status_obj, "value", str(status_obj))
        return RAGResponse(
            answer=answer_text,
            retrieved_chunks=chunks,
            citations_used=extract_citation_indices(answer_text),
            counter_evidence=counter_evidence,
            latency_ms={"total_ms": total_ms},
            model_info={
                "generator": "evidencetrace-extractive",
                "backend": self._backend,
                "status": status_val,
                "adapter": "evidencetrace",
            },
        )

    @staticmethod
    def _render_answer_text(ans: Any) -> str:
        try:
            from evidencetrace.render import render_answer  # type: ignore[import-not-found]

            return render_answer(ans)
        except Exception:
            summary = str(getattr(ans, "summary", ""))
            findings = list(getattr(ans, "findings", None) or [])
            lines = [summary] if summary else []
            for idx, finding in enumerate(findings, start=1):
                span = getattr(finding, "span", None)
                text = str(getattr(span, "text", "") or getattr(finding, "text", ""))
                lines.append(f"[{idx}] {text}")
            return "\n".join(lines)
