"""Tests for Layer E — Ingestion Coverage Gate & Raster/Scanned PDF Challenge Track."""

from __future__ import annotations

from pathlib import Path

from rageval.metrics.ingestion import (
    audit_corpus,
    classify_page_text,
    compute_effective_recall,
    create_raster_scanned_pdf,
)


def test_corpus_audit_catches_scanned_garbled_and_low_density(tmp_path: Path):
    # 1. Healthy markdown doc
    (tmp_path / "healthy.md").write_text(
        "The spinal cord maximum point dose constraint is 45 Gy (4500 cGy) in conventional 2 Gy/fx radiotherapy.",
        encoding="utf-8",
    )
    # 2. Garbled encoding doc
    (tmp_path / "garbled.txt").write_text(
        "(cid:12) (cid:44) (cid:91) (cid:102) broken font table",
        encoding="utf-8",
    )
    # 3. Low density figure caption
    (tmp_path / "figure.txt").write_text("Figure 1: Dose-volume histogram.", encoding="utf-8")
    # 4. Programmatically generated image-only raster PDF
    create_raster_scanned_pdf(tmp_path / "scanned.pdf")

    report = audit_corpus(tmp_path)
    assert report.total_files == 4
    assert report.total_pages == 4
    assert report.healthy_pages == 1
    assert report.empty_or_scanned_pages == 1
    assert report.garbled_encoding_pages == 1
    assert report.low_density_pages == 1
    assert report.ingestion_coverage_pct == 0.25

    # Pipeline with 100% recall on text-only subset still gets penalized to 0.25 effective recall!
    assert compute_effective_recall(report.ingestion_coverage_pct, 1.0) == 0.25
    assert compute_effective_recall(0.7, 0.9) == 0.63


def test_classify_page_text_thresholds():
    assert classify_page_text("a.pdf", 1, "").status == "empty_or_scanned"
    assert classify_page_text("a.pdf", 2, "(cid:1) (cid:2) (cid:3) text").status == "garbled_encoding"
    assert classify_page_text("a.pdf", 3, "Fig. 2: Kidney DVH curve.").status == "low_density"
    assert classify_page_text("a.pdf", 4, "A" * 120).status == "ok"
