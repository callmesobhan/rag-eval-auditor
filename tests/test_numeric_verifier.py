"""Tests for Layer C — Deterministic Numeric, Unit, & Equation Verifier."""

from __future__ import annotations

from rageval.metrics.numeric import audit_numeric_fidelity, extract_quantities, normalize_quantity
from rageval.schemas import RetrievedChunk


def test_unit_normalization_equivalences():
    v1, u1, d1 = normalize_quantity(4500, "cGy")
    v2, u2, d2 = normalize_quantity(45, "Gy")
    assert d1 == d2 == "dose"
    assert u1 == u2 == "Gy"
    assert abs(v1 - v2) < 1e-6

    t1, tu1, _ = normalize_quantity(6.65, "days")
    t2, tu2, _ = normalize_quantity(159.6, "hours")
    assert tu1 == tu2 == "h"
    assert abs(t1 - t2) < 1e-6

    a1, _, _ = normalize_quantity(7400, "MBq")
    a2, _, _ = normalize_quantity(7.4, "GBq")
    assert abs(a1 - a2) < 1e-6


def test_catches_one_digit_and_ten_x_unit_slips():
    chunks = [
        RetrievedChunk(
            rank=1,
            chunk_id="c1",
            source="dosimetry.md",
            page=1,
            text="Spinal cord Dmax constraint is 45 Gy (4500 cGy) at 2 Gy/fx.",
        )
    ]

    # Exact unit-converted match passes
    ok_res = audit_numeric_fidelity(
        "The spinal cord Dmax limit is 4500 cGy [1].",
        chunks,
        citations_used=[1],
    )
    assert ok_res.numeric_fidelity_rate == 1.0
    assert ok_res.hard_numeric_contradiction_count == 0

    # 1-digit slip (46 Gy vs 45 Gy) fails strictly
    slip_res = audit_numeric_fidelity(
        "The spinal cord Dmax limit is 46 Gy [1].",
        chunks,
        citations_used=[1],
    )
    assert slip_res.numeric_fidelity_rate == 0.0
    assert slip_res.hard_numeric_contradiction_count == 1
    assert slip_res.contradictions[0]["answer_raw"] == "46 Gy"

    # 10x unit slip (450 cGy = 4.5 Gy vs 45 Gy) fails strictly
    unit_slip = audit_numeric_fidelity(
        "The spinal cord Dmax limit is 450 cGy [1].",
        chunks,
        citations_used=[1],
    )
    assert unit_slip.numeric_fidelity_rate == 0.0
    assert unit_slip.hard_numeric_contradiction_count == 1


def test_extracts_diverse_clinical_and_physics_units():
    text = "Administer 7.4 GBq with eGFR >= 40 mL/min, margin 5 mm, and risk < 0.2%."
    qs = extract_quantities(text)
    dims = {q.dimension for q in qs}
    assert {"activity", "flow", "length", "ratio"}.issubset(dims)
