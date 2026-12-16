"""Structured JSON, Markdown leaderboard, and side-by-side HTML comparison report generator."""

from __future__ import annotations

import html
import json
from pathlib import Path

from rageval.runner import BenchmarkResult

LEADERBOARD_METRICS = [
    ("recall_at_5", "Recall@5"),
    ("mrr_at_5", "MRR@5"),
    ("ndcg_at_5", "nDCG@5"),
    ("context_precision", "Ctx Prec"),
    ("context_recall", "Ctx Rec"),
    ("effective_recall", "Eff Rec"),
    ("faithfulness", "Faithful"),
    ("answer_relevancy", "Relevancy"),
    ("answer_correctness", "Correct"),
    ("numeric_fidelity_rate", "Num Fid"),
    ("hard_numeric_contradiction_count", "Num Contr"),
    ("citation_precision", "Cit Prec"),
    ("targeted_entailment_rate", "Cit Rec"),
    ("citation_f1", "Cit F1"),
    ("uncited_factual_claim_rate", "Uncited"),
    ("retriever_claim_recall", "Claim Rec"),
    ("generator_hallucination_rate", "Halluc"),
    ("negative_rejection_score", "Neg Rej"),
    ("counter_evidence_f1", "CE F1"),
    ("false_positive_elimination_rate", "FP Elim"),
    ("style_compliance_score", "Style"),
]


def _fmt(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.3f}"


def render_markdown_report(result: BenchmarkResult) -> str:
    """Render a comprehensive Markdown leaderboard & A/B statistical comparison report."""
    lines: list[str] = [
        f"# RAG Eval Auditor Report — `{result.run_id}`",
        "",
        f"- **Generated (UTC):** `{result.created_at_utc}`",
        f"- **Dataset SHA-256:** `{result.dataset_sha256 or 'unverified'}`",
        f"- **Reference-Free Mode:** `{result.reference_free}`",
        "",
    ]

    # Layer E: Corpus Ingestion Coverage Gate
    if result.corpus_audit is not None:
        ca = result.corpus_audit
        lines.extend(
            [
                "## Layer E — Corpus Ingestion Coverage Gate",
                "",
                f"- **Corpus:** `{ca.corpus_dir}` ({ca.total_files} files, {ca.total_pages} pages)",
                f"- **Ingestion Coverage:** `{ca.ingestion_coverage_pct * 100:.1f}%` "
                f"(healthy={ca.healthy_pages}, empty/scanned={ca.empty_or_scanned_pages}, "
                f"garbled={ca.garbled_encoding_pages}, low_density={ca.low_density_pages})",
                "",
            ]
        )

    # Leaderboard
    lines.extend(["## 6-Layer Pipeline Leaderboard", ""])
    headers = ["Pipeline", "Cov%", "p50 ms", "p95 ms"] + [label for _, label in LEADERBOARD_METRICS]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for name, summary in result.pipeline_summaries.items():
        row = [
            f"`{name}`",
            f"{summary.ingestion_coverage_pct * 100:.1f}%",
            _fmt(summary.latency.get("p50_ms")),
            _fmt(summary.latency.get("p95_ms")),
        ]
        for key, _ in LEADERBOARD_METRICS:
            row.append(_fmt(summary.mean_metrics.get(key)))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # Statistical A/B Comparison
    if result.pairwise_comparisons:
        lines.extend(
            [
                "## Statistical A/B Comparison (Paired Bootstrap 95% CI & Significance)",
                "",
                "| Metric | Pipeline A | Pipeline B | n | Mean A | Mean B | Diff (B-A) | 95% CI | Perm p | Wilcoxon p | Sig (p<0.05) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for comp in result.pairwise_comparisons:
            ci_str = f"[{comp.ci95_low:+.3f}, {comp.ci95_high:+.3f}]"
            sig_str = "YES" if comp.significant_at_05 else "no"
            lines.append(
                f"| `{comp.metric}` | `{comp.pipeline_a}` | `{comp.pipeline_b}` | {comp.n_paired} | "
                f"{comp.mean_a:.3f} | {comp.mean_b:.3f} | {comp.mean_diff_b_minus_a:+.3f} | {ci_str} | "
                f"{comp.permutation_p_value:.4f} | {_fmt(comp.wilcoxon_p_value)} | {sig_str} |"
            )
        lines.append("")

    # Judge Telemetry & Guard Warnings
    lines.extend(["## Judge Telemetry & Guard Warnings", ""])
    lines.append("```json")
    lines.append(json.dumps(result.judge_telemetry, indent=2))
    lines.append("```")
    lines.append("")

    all_warnings = [
        (name, w)
        for name, summary in result.pipeline_summaries.items()
        for w in summary.warnings
    ]
    if all_warnings:
        lines.append("### Warnings")
        for name, w in all_warnings:
            lines.append(f"- **`{name}`**: {w}")
        lines.append("")

    return "\n".join(lines)


def render_html_report(result: BenchmarkResult) -> str:
    """Render a standalone, dependency-free HTML side-by-side comparison report."""
    rows_html: list[str] = []
    for name, summary in result.pipeline_summaries.items():
        cells = [
            f"<td><strong>{html.escape(name)}</strong></td>",
            f"<td>{summary.ingestion_coverage_pct * 100:.1f}%</td>",
            f"<td>{html.escape(_fmt(summary.latency.get('p50_ms')))}</td>",
            f"<td>{html.escape(_fmt(summary.latency.get('p95_ms')))}</td>",
        ]
        for key, _ in LEADERBOARD_METRICS:
            cells.append(f"<td>{html.escape(_fmt(summary.mean_metrics.get(key)))}</td>")
        rows_html.append("<tr>" + "".join(cells) + "</tr>")

    header_cells = ["Pipeline", "Cov%", "p50 ms", "p95 ms"] + [lbl for _, lbl in LEADERBOARD_METRICS]
    thead = "".join(f"<th>{html.escape(h)}</th>" for h in header_cells)

    comp_rows: list[str] = []
    for comp in result.pairwise_comparisons:
        badge = "<span class='sig'>YES</span>" if comp.significant_at_05 else "no"
        comp_rows.append(
            "<tr>"
            f"<td><code>{html.escape(comp.metric)}</code></td>"
            f"<td>{html.escape(comp.pipeline_a)}</td>"
            f"<td>{html.escape(comp.pipeline_b)}</td>"
            f"<td>{comp.mean_a:.3f}</td>"
            f"<td>{comp.mean_b:.3f}</td>"
            f"<td>{comp.mean_diff_b_minus_a:+.3f}</td>"
            f"<td>[{comp.ci95_low:+.3f}, {comp.ci95_high:+.3f}]</td>"
            f"<td>{comp.permutation_p_value:.4f}</td>"
            f"<td>{html.escape(_fmt(comp.wilcoxon_p_value))}</td>"
            f"<td>{badge}</td>"
            "</tr>"
        )

    comp_section = ""
    if comp_rows:
        comp_section = (
            "<h2>Statistical A/B Comparison</h2>"
            "<table><thead><tr>"
            "<th>Metric</th><th>Pipeline A</th><th>Pipeline B</th><th>Mean A</th><th>Mean B</th>"
            "<th>Diff (B-A)</th><th>95% Bootstrap CI</th><th>Perm p</th><th>Wilcoxon p</th><th>Sig</th>"
            "</tr></thead><tbody>"
            + "".join(comp_rows)
            + "</tbody></table>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>RAG Eval Auditor — {html.escape(result.run_id)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; color: #1f2937; background: #f9fafb; }}
  h1, h2 {{ color: #111827; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; margin: 16px 0; font-size: 13px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  th, td {{ border: 1px solid #e5e7eb; padding: 8px 10px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f3f4f6; font-weight: 600; }}
  .sig {{ background: #dcfce7; color: #166534; padding: 2px 6px; border-radius: 4px; font-weight: 600; }}
  .meta {{ font-size: 13px; color: #4b5563; margin-bottom: 16px; }}
</style>
</head>
<body>
  <h1>RAG Eval Auditor Report — {html.escape(result.run_id)}</h1>
  <div class="meta">
    UTC: <code>{html.escape(result.created_at_utc)}</code> |
    Dataset SHA-256: <code>{html.escape(result.dataset_sha256 or "unverified")}</code> |
    Reference-Free: <code>{result.reference_free}</code>
  </div>
  <h2>6-Layer Pipeline Leaderboard</h2>
  <table>
    <thead><tr>{thead}</tr></thead>
    <tbody>{"".join(rows_html)}</tbody>
  </table>
  {comp_section}
</body>
</html>
"""


def write_reports(result: BenchmarkResult, output_dir: Path | str) -> dict[str, Path]:
    """Write `report.json`, `report.md`, and `report.html` to `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "report.json"
    md_path = out / "report.md"
    html_path = out / "report.html"

    json_path.write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_report(result), encoding="utf-8")
    html_path.write_text(render_html_report(result), encoding="utf-8")
    return {"json": json_path, "markdown": md_path, "html": html_path}
