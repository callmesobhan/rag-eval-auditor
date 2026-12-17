"""Unified 6-layer benchmark runner with JSONL checkpoint & resume."""

from __future__ import annotations

import itertools
import json
import re
import resource
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rageval.adapters.base import RAGPipelineAdapter
from rageval.judges.base import JudgeClient, check_self_preference
from rageval.judges.consensus import DualJudgeConsensus
from rageval.metrics.adversarial import evaluate_counter_evidence, evaluate_style_calibration
from rageval.metrics.citations import audit_citations
from rageval.metrics.ingestion import CorpusAuditReport, audit_corpus, compute_effective_recall
from rageval.metrics.ir import compute_ir_metrics
from rageval.metrics.numeric import audit_numeric_fidelity
from rageval.metrics.ragas_bridge import compute_ragas_metrics
from rageval.metrics.ragchecker import audit_claim_diagnostics
from rageval.metrics.rgb import evaluate_rgb_robustness
from rageval.schemas import EvalCase, EvalRecord, IngestReport
from rageval.stats import PairwiseMetricComparison, compare_two_pipelines, summarize_latency


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_") or "pipeline"


def _peak_memory_stats() -> dict[str, float | None]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # macOS ru_maxrss is in bytes; Linux is in KiB
    rss_mb = (
        usage.ru_maxrss / (1024.0 * 1024.0)
        if sys.platform == "darwin"
        else usage.ru_maxrss / 1024.0
    )
    peak_vram_mb: float | None = None
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    except Exception:
        peak_vram_mb = None
    return {"peak_ram_mb": round(rss_mb, 2), "peak_vram_mb": peak_vram_mb}


def load_checkpoint_records(records_path: Path) -> list[EvalRecord]:
    """Load previously completed per-question records from a JSONL checkpoint file."""
    if not records_path.exists():
        return []
    records: list[EvalRecord] = []
    with open(records_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(EvalRecord.from_dict(json.loads(stripped)))
    return records


def append_checkpoint_record(records_path: Path, record: EvalRecord) -> None:
    """Append a single completed `EvalRecord` atomically as one JSONL line."""
    records_path.parent.mkdir(parents=True, exist_ok=True)
    with open(records_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        f.flush()


@dataclass
class PipelineSummary:
    pipeline_name: str
    num_cases: int
    ingest_report: dict[str, Any] | None
    ingestion_coverage_pct: float
    mean_metrics: dict[str, float | None]
    latency: dict[str, float | None]
    memory: dict[str, float | None]
    warnings: list[str] = field(default_factory=list)
    model_info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_name": self.pipeline_name,
            "num_cases": self.num_cases,
            "ingest_report": self.ingest_report,
            "ingestion_coverage_pct": self.ingestion_coverage_pct,
            "mean_metrics": self.mean_metrics,
            "latency": self.latency,
            "memory": self.memory,
            "warnings": self.warnings,
            "model_info": self.model_info,
        }


@dataclass
class BenchmarkResult:
    run_id: str
    created_at_utc: str
    dataset_sha256: str | None
    reference_free: bool
    corpus_audit: CorpusAuditReport | None
    pipeline_summaries: dict[str, PipelineSummary]
    pairwise_comparisons: list[PairwiseMetricComparison]
    judge_telemetry: dict[str, Any]
    records_by_pipeline: dict[str, list[EvalRecord]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at_utc": self.created_at_utc,
            "dataset_sha256": self.dataset_sha256,
            "reference_free": self.reference_free,
            "corpus_audit": self.corpus_audit.to_dict() if self.corpus_audit else None,
            "pipeline_summaries": {k: v.to_dict() for k, v in self.pipeline_summaries.items()},
            "pairwise_comparisons": [c.to_dict() for c in self.pairwise_comparisons],
            "judge_telemetry": self.judge_telemetry,
        }


class BenchmarkRunner:
    """Executes all 6 evaluation layers across one or more RAG adapters with checkpoint/resume."""

    def __init__(
        self,
        *,
        output_root: Path | str = "runs",
        judge: JudgeClient | DualJudgeConsensus | None = None,
        reference_free: bool = False,
        seed: int = 42,
    ) -> None:
        self.output_root = Path(output_root)
        self.judge = judge
        self.reference_free = reference_free
        self.seed = seed

    def _judge_models(self) -> list[str]:
        if self.judge is None:
            return []
        if isinstance(self.judge, DualJudgeConsensus):
            return self.judge.models
        return [self.judge.model]

    def _collect_judge_telemetry(self) -> dict[str, Any]:
        if self.judge is None:
            return {"enabled": False}
        if isinstance(self.judge, DualJudgeConsensus):
            return {
                "enabled": True,
                "mode": "dual_consensus",
                "consensus": self.judge.agreement_report().to_dict(),
                "judge_a": self.judge.judge_a.telemetry.to_dict(),
                "judge_b": self.judge.judge_b.telemetry.to_dict(),
            }
        return {
            "enabled": True,
            "mode": "single",
            "model": self.judge.model,
            "telemetry": self.judge.telemetry.to_dict(),
        }

    def evaluate_case(
        self,
        *,
        run_id: str,
        adapter: RAGPipelineAdapter,
        case: EvalCase,
        ingestion_coverage_pct: float,
    ) -> EvalRecord:
        response = adapter.query(
            case.question,
            style=case.style,
            length=case.length,
            top_k=case.top_k,
            check_counter_evidence=case.check_counter_evidence,
        )

        # Layer A: IR + RAGAS
        ir_metrics = compute_ir_metrics(response.retrieved_chunks, case)
        ragas_metrics = compute_ragas_metrics(
            case, response, self.judge, reference_free=self.reference_free
        )

        # Layer B: Anti-Self-Preference Guard
        gen_model = str(response.model_info.get("generator") or "")
        warnings = check_self_preference(gen_model, self._judge_models())

        # Layer C: Deterministic Numeric, Unit, & Equation Verifier
        cf_trap = case.metadata.get("counterfactual_trap")
        num_audit = audit_numeric_fidelity(
            response.answer,
            response.retrieved_chunks,
            citations_used=response.citations_used,
            reference_answer=None if self.reference_free else case.reference_answer,
            refuted_traps=[str(cf_trap)] if cf_trap else None,
        )

        # Layer D: Per-Sentence Citation Attribution Auditor (ALCE Precision/Recall + Laundering)
        cit_audit = audit_citations(response.answer, response.retrieved_chunks)

        # Layer E: Coverage-Adjusted Effective Recall
        base_recall = (
            ragas_metrics.get("context_recall")
            if ragas_metrics.get("context_recall") is not None
            else ir_metrics.get("recall_at_5")
        )
        eff_recall = compute_effective_recall(ingestion_coverage_pct, base_recall)

        # Layer F: Adversarial Counter-Evidence, Style Calibration, RAGChecker & RGB Robustness
        ce_audit = evaluate_counter_evidence(
            response.counter_evidence,
            case.counter_evidence_expectation,
        )
        style_audit = evaluate_style_calibration(
            response.answer,
            response.retrieved_chunks,
            style=case.style,
            length=case.length,
        )
        rc_audit = audit_claim_diagnostics(
            response.answer,
            response.retrieved_chunks,
            case,
            reference_free=self.reference_free,
        )
        rgb_audit = evaluate_rgb_robustness(
            response.answer,
            response.retrieved_chunks,
            case,
        )
        if style_audit.style_distorted_metrics:
            warnings.append(
                f"STYLE_DISTORTION_FLAG: {', '.join(style_audit.style_distorted_metrics)} "
                f"may be distorted under style={case.style!r}, length={case.length!r}."
            )

        metrics: dict[str, float | None] = {
            **ir_metrics,
            **ragas_metrics,
            "numeric_fidelity_rate": num_audit.numeric_fidelity_rate,
            "hard_numeric_contradiction_count": float(num_audit.hard_numeric_contradiction_count),
            "citation_validity_rate": cit_audit.citation_validity_rate,
            "targeted_entailment_rate": cit_audit.targeted_entailment_rate,
            "citation_precision": cit_audit.citation_precision,
            "citation_f1": cit_audit.citation_f1,
            "uncited_factual_claim_rate": cit_audit.uncited_factual_claim_rate,
            "citation_laundering_count": float(cit_audit.citation_laundering_count),
            "ingestion_coverage_pct": ingestion_coverage_pct,
            "effective_recall": eff_recall,
            "counter_evidence_precision": ce_audit.precision,
            "counter_evidence_recall": ce_audit.recall,
            "counter_evidence_f1": ce_audit.f1,
            "false_positive_elimination_rate": ce_audit.false_positive_elimination_rate,
            "style_compliance_score": style_audit.style_compliance_score,
            "retriever_claim_recall": rc_audit.retriever_claim_recall,
            "generator_context_utilization": rc_audit.generator_context_utilization,
            "generator_self_knowledge_rate": rc_audit.generator_self_knowledge_rate,
            "generator_hallucination_rate": rc_audit.generator_hallucination_rate,
            "generator_noise_sensitivity_rate": rc_audit.generator_noise_sensitivity_rate,
            "negative_rejection_score": rgb_audit.negative_rejection_score,
            "counterfactual_robustness_score": rgb_audit.counterfactual_robustness_score,
            "retrieval_noise_ratio": rgb_audit.retrieval_noise_ratio,
        }

        diagnostics = {
            "numeric": num_audit.to_dict(),
            "citations": cit_audit.to_dict(),
            "counter_evidence": ce_audit.to_dict(),
            "style": style_audit.to_dict(),
            "ragchecker": rc_audit.to_dict(),
            "rgb": rgb_audit.to_dict(),
        }

        return EvalRecord(
            run_id=run_id,
            pipeline_name=adapter.name,
            case_id=case.case_id,
            track=case.track,
            question=case.question,
            response=response,
            metrics=metrics,
            diagnostics=diagnostics,
            warnings=warnings,
        )

    def run(
        self,
        adapters: list[RAGPipelineAdapter],
        cases: list[EvalCase],
        *,
        corpus_dir: Path | str | None = None,
        run_id: str | None = None,
        dataset_sha256: str | None = None,
        ingest_corpus: bool = True,
        resume: bool = True,
    ) -> BenchmarkResult:
        rid = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
        run_dir = self.output_root / rid
        run_dir.mkdir(parents=True, exist_ok=True)

        # Layer E: Corpus Ingestion Coverage Gate before running RAGAS
        corpus_audit: CorpusAuditReport | None = None
        if corpus_dir is not None:
            corpus_audit = audit_corpus(corpus_dir)

        records_by_pipeline: dict[str, list[EvalRecord]] = {}
        pipeline_summaries: dict[str, PipelineSummary] = {}

        for adapter in adapters:
            slug = _slugify(adapter.name)
            records_path = run_dir / slug / "records.jsonl"

            ingest_rep: IngestReport | None = None
            if ingest_corpus and corpus_dir is not None:
                ingest_rep = adapter.ingest(Path(corpus_dir))

            # Use adapter-emitted diagnostics if available, otherwise raw corpus audit
            if ingest_rep and ingest_rep.page_diagnostics:
                pipeline_audit = audit_corpus(
                    corpus_dir or ".",
                    external_diagnostics=ingest_rep.page_diagnostics,
                )
                coverage_pct = pipeline_audit.ingestion_coverage_pct
            elif corpus_audit is not None:
                coverage_pct = corpus_audit.ingestion_coverage_pct
            else:
                coverage_pct = 1.0

            existing_records = load_checkpoint_records(records_path) if resume else []
            completed_ids = {r.case_id for r in existing_records}
            pipeline_records = list(existing_records)

            for case in cases:
                if case.case_id in completed_ids:
                    continue
                rec = self.evaluate_case(
                    run_id=rid,
                    adapter=adapter,
                    case=case,
                    ingestion_coverage_pct=coverage_pct,
                )
                append_checkpoint_record(records_path, rec)
                pipeline_records.append(rec)

            records_by_pipeline[adapter.name] = pipeline_records
            pipeline_summaries[adapter.name] = self._summarize_pipeline(
                adapter_name=adapter.name,
                records=pipeline_records,
                ingest_report=ingest_rep,
                coverage_pct=coverage_pct,
            )

        # Statistical comparison across all pairs of evaluated pipelines
        pairwise: list[PairwiseMetricComparison] = []
        names = [a.name for a in adapters]
        for name_a, name_b in itertools.combinations(names, 2):
            pairwise.extend(
                compare_two_pipelines(
                    name_a,
                    records_by_pipeline[name_a],
                    name_b,
                    records_by_pipeline[name_b],
                    seed=self.seed,
                )
            )

        result = BenchmarkResult(
            run_id=rid,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            dataset_sha256=dataset_sha256,
            reference_free=self.reference_free,
            corpus_audit=corpus_audit,
            pipeline_summaries=pipeline_summaries,
            pairwise_comparisons=pairwise,
            judge_telemetry=self._collect_judge_telemetry(),
            records_by_pipeline=records_by_pipeline,
        )
        (run_dir / "summary.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return result

    @staticmethod
    def _summarize_pipeline(
        *,
        adapter_name: str,
        records: list[EvalRecord],
        ingest_report: IngestReport | None,
        coverage_pct: float,
    ) -> PipelineSummary:
        metric_keys: set[str] = set()
        for rec in records:
            metric_keys.update(rec.metrics.keys())

        mean_metrics: dict[str, float | None] = {}
        for key in sorted(metric_keys):
            vals = [float(r.metrics[key]) for r in records if isinstance(r.metrics.get(key), (int, float))]
            mean_metrics[key] = round(sum(vals) / len(vals), 4) if vals else None

        latencies = [
            float(r.response.latency_ms.get("total_ms", 0.0))
            for r in records
            if "total_ms" in r.response.latency_ms
        ]
        all_warnings = sorted({w for r in records for w in r.warnings})
        model_info = dict(records[0].response.model_info) if records else {}

        return PipelineSummary(
            pipeline_name=adapter_name,
            num_cases=len(records),
            ingest_report=ingest_report.to_dict() if ingest_report else None,
            ingestion_coverage_pct=coverage_pct,
            mean_metrics=mean_metrics,
            latency=summarize_latency(latencies),
            memory=_peak_memory_stats(),
            warnings=all_warnings,
            model_info=model_info,
        )
