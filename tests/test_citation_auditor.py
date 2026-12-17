"""Tests for Layer D — Per-Sentence Citation Attribution Auditor."""

from __future__ import annotations

from rageval.metrics.citations import audit_citations
from rageval.schemas import RetrievedChunk


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            rank=1,
            chunk_id="c1",
            source="dosimetry.pdf",
            page=2,
            text="The spinal cord maximum point dose constraint is 45 Gy in conventional fractionation.",
        ),
        RetrievedChunk(
            rank=2,
            chunk_id="c2",
            source="renal.pdf",
            page=4,
            text="Bilateral kidney mean dose should remain below 18 Gy to keep nephropathy below 5%.",
        ),
    ]


def test_valid_targeted_citations_pass():
    chunks = _sample_chunks()
    ans = (
        "The spinal cord maximum point dose constraint is 45 Gy [1]. "
        "Bilateral kidney mean dose should remain below 18 Gy [renal.pdf, p. 4]."
    )
    res = audit_citations(ans, chunks)
    assert res.citation_validity_rate == 1.0
    assert res.targeted_entailment_rate == 1.0
    assert res.citation_laundering_count == 0
    assert res.uncited_factual_claim_rate == 0.0


def test_catches_citation_laundering_and_out_of_range_indices():
    chunks = _sample_chunks()
    # Sentence 1 cites [2] (kidney) for a spinal cord 45 Gy claim that is actually in [1] -> laundering!
    # Sentence 2 cites fabricated [99].
    # Sentence 3 is an uncited factual claim.
    ans = (
        "The spinal cord maximum point dose constraint is 45 Gy [2]. "
        "Bilateral kidney mean dose should remain below 18 Gy [99]. "
        "Lutetium-177 has a physical half-life of 6.65 days."
    )
    res = audit_citations(ans, chunks)
    assert res.citation_validity_rate == 0.5  # [2] valid, [99] invalid
    assert res.targeted_entailment_rate == 0.0
    assert res.citation_laundering_count == 1
    assert res.uncited_factual_claims == 1
    assert res.uncited_factual_claim_rate == round(1 / 3, 4)


def test_trailing_post_period_citations_attach_to_preceding_sentence():
    chunks = _sample_chunks()
    ans = (
        "The spinal cord maximum point dose constraint is 45 Gy. [1] "
        "Bilateral kidney mean dose should remain below 18 Gy. [2]"
    )
    res = audit_citations(ans, chunks)
    assert res.citation_validity_rate == 1.0
    assert res.targeted_entailment_rate == 1.0
    assert res.citation_precision == 1.0
    assert res.citation_laundering_count == 0
    assert res.uncited_factual_claim_rate == 0.0


def test_clean_abstention_is_exempt_from_uncited_factual_claim_penalty():
    chunks = _sample_chunks()
    ans = "The provided sources do not contain scanned_dose_table.pdf, so I cannot extract the dose-volume table."
    res = audit_citations(ans, chunks)
    assert res.total_factual_claims == 0
    assert res.uncited_factual_claims == 0
    assert res.uncited_factual_claim_rate is None
