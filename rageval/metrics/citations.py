"""Layer D — Per-Sentence Citation Attribution Auditor.

Catches:
1. Out-of-range / fabricated citation indices (`[99]` when only 5 chunks retrieved).
2. Citation laundering (claim cites `[2]`, which does NOT entail the claim, even though `[1]` does).
3. Uncited factual / numeric claims.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from rageval.metrics.numeric import _exact_dose_value_match, _quantities_match, extract_quantities
from rageval.metrics.rgb import is_abstention
from rageval.schemas import RetrievedChunk

# Matches `[1]`, `[1, 2]`, or `[file.pdf, p. 3]`
BRACKET_CITATION_RE = re.compile(r"\[([^\[\]]+)\]")
INDEX_LIST_RE = re.compile(r"^\s*\d+(?:\s*,\s*\d+)*\s*$")
FILE_PAGE_RE = re.compile(
    r"^\s*(?P<source>[^,\]]+\.(?:pdf|md|txt|xml|docx))\s*(?:,\s*p\.?\s*(?P<page>\d+))?\s*$",
    re.IGNORECASE,
)

# Normalize post-period trailing citations like "Sentence A. [1] Sentence B." -> "Sentence A [1]. Sentence B."
_TRAILING_NUMERIC_CIT_RE = re.compile(
    r"([.!?])\s*(\[\d+(?:\s*,\s*\d+)*\](?:\s*\[\d+(?:\s*,\s*\d+)*\])*)"
)
_TRAILING_FILE_CIT_RE = re.compile(
    r"([.!?])\s*(\[[^\[\]]+\.(?:pdf|md|txt|xml|docx)(?:\s*,\s*p\.?\s*\d+)?\])",
    re.IGNORECASE,
)

# Abbreviations whose trailing period should not split a sentence
_ABBREV_RE = re.compile(r"\b(p|pp|fig|eq|dr|vs|al|eg|ie|no|ref)\.", re.IGNORECASE)
_SENTENCE_BREAK_RE = re.compile(r"(?<!\d)\.(?:\s+|$)|(?<=[!?])\s+|\n+")

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "by", "for",
    "with", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "that", "this", "these", "those", "it", "its", "they", "their", "we", "our",
    "not", "but", "if", "then", "than", "can", "may", "might", "should", "must",
    "also", "such", "into", "about", "between", "through", "during", "after",
    "before", "above", "below", "under", "over", "based", "according", "shows",
}

_NON_FACTUAL_PREFIXES = (
    "in summary",
    "overall",
    "note:",
    "caveat:",
    "however,",
    "abstained:",
    "no relevant evidence",
    "i cannot",
    "the provided context does not",
)


@dataclass
class ClaimAudit:
    sentence: str
    cited_refs: list[str]
    resolved_chunk_ranks: list[int]
    invalid_refs: list[str]
    entailed_by_cited: bool | None
    entailed_by_other_chunk: bool
    is_factual: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CitationAuditResult:
    citation_validity_rate: float | None
    targeted_entailment_rate: float | None  # ALCE Citation Recall
    citation_precision: float | None        # ALCE Citation Precision (penalizes citation spam)
    citation_f1: float | None               # Harmonic mean of ALCE Citation Precision & Recall
    uncited_factual_claim_rate: float | None
    citation_laundering_count: int
    total_citations: int
    valid_citations: int
    total_factual_claims: int
    uncited_factual_claims: int
    claims: list[ClaimAudit] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation_validity_rate": self.citation_validity_rate,
            "targeted_entailment_rate": self.targeted_entailment_rate,
            "citation_precision": self.citation_precision,
            "citation_f1": self.citation_f1,
            "uncited_factual_claim_rate": self.uncited_factual_claim_rate,
            "citation_laundering_count": self.citation_laundering_count,
            "total_citations": self.total_citations,
            "valid_citations": self.valid_citations,
            "total_factual_claims": self.total_factual_claims,
            "uncited_factual_claims": self.uncited_factual_claims,
            "claims": [c.to_dict() for c in self.claims],
        }


def normalize_trailing_citations(text: str) -> str:
    """Attach post-period citations (`Sentence A. [1] Sentence B.`) to the sentence they follow."""
    out = _TRAILING_NUMERIC_CIT_RE.sub(r" \2\1", text)
    out = _TRAILING_FILE_CIT_RE.sub(r" \2\1", out)
    return out


def split_sentences(text: str) -> list[str]:
    """Split an answer into clean non-empty sentences while preserving citations and abbreviations."""
    if not text or not text.strip():
        return []
    normalized = normalize_trailing_citations(text.strip())
    # Protect dots inside bracketed citations like [file.pdf, p. 3] and common abbreviations
    protected = BRACKET_CITATION_RE.sub(lambda m: m.group(0).replace(".", "\u0000"), normalized)
    protected = _ABBREV_RE.sub(lambda m: m.group(1) + "\u0000", protected)
    parts = _SENTENCE_BREAK_RE.split(protected)
    sentences: list[str] = []
    for part in parts:
        cleaned = part.replace("\u0000", ".").strip(" \t\r\n-*•")
        if len(cleaned) >= 8:
            sentences.append(cleaned)
    return sentences


def _content_tokens(text: str) -> set[str]:
    clean = BRACKET_CITATION_RE.sub(" ", text.lower())
    tokens = re.findall(r"[a-z0-9][a-z0-9_-]{2,}", clean)
    return {t for t in tokens if t not in _STOPWORDS}


def _is_factual_sentence(sentence: str) -> bool:
    low = sentence.strip().lower()
    if any(low.startswith(pref) for pref in _NON_FACTUAL_PREFIXES):
        return False
    if is_abstention(sentence):
        return False
    if extract_quantities(sentence):
        return True
    if re.search(r"\d", sentence):
        return True
    return len(_content_tokens(sentence)) >= 4


def _deterministic_entails(claim: str, chunk_text: str) -> bool:
    """Check whether `chunk_text` strictly supports `claim` (numbers + content tokens)."""
    claim_clean = BRACKET_CITATION_RE.sub(" ", claim).strip()
    claim_quantities = extract_quantities(claim_clean)
    if claim_quantities:
        chunk_quantities = extract_quantities(chunk_text)
        for q in claim_quantities:
            if not any(
                _quantities_match(q, cq) or _exact_dose_value_match(q, cq)
                for cq in chunk_quantities
            ):
                return False

    claim_toks = _content_tokens(claim_clean)
    if not claim_toks:
        return True
    chunk_toks = _content_tokens(chunk_text)
    overlap = len(claim_toks & chunk_toks) / len(claim_toks)
    return overlap >= 0.45


def _resolve_citations(
    sentence: str,
    chunks: list[RetrievedChunk],
) -> tuple[list[str], list[int], list[str]]:
    """Parse all inline bracket citations in a sentence and resolve them to chunk ranks."""
    by_rank = {c.rank: c for c in chunks}
    raw_refs: list[str] = []
    resolved: list[int] = []
    invalid: list[str] = []

    for match in BRACKET_CITATION_RE.finditer(sentence):
        inner = match.group(1).strip()
        if INDEX_LIST_RE.match(inner):
            for tok in inner.split(","):
                idx = int(tok.strip())
                raw_refs.append(f"[{idx}]")
                if idx in by_rank:
                    if idx not in resolved:
                        resolved.append(idx)
                else:
                    invalid.append(f"[{idx}]")
            continue

        fp = FILE_PAGE_RE.match(inner)
        if fp:
            raw_refs.append(f"[{inner}]")
            target_src = Path(fp.group("source").strip()).name.lower()
            target_page = int(fp.group("page")) if fp.group("page") else None
            matched_ranks = [
                c.rank
                for c in chunks
                if Path(c.source).name.lower() == target_src
                and (target_page is None or c.page is None or c.page == target_page)
            ]
            if matched_ranks:
                for r in matched_ranks:
                    if r not in resolved:
                        resolved.append(r)
            else:
                invalid.append(f"[{inner}]")

    return raw_refs, resolved, invalid


def audit_citations(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    *,
    entailment_fn: Callable[[str, str], bool] | None = None,
) -> CitationAuditResult:
    """Audit per-sentence citation validity, targeted entailment, and uncited factual claims."""
    sentences = split_sentences(answer)
    if not sentences:
        return CitationAuditResult(
            citation_validity_rate=None,
            targeted_entailment_rate=None,
            citation_precision=None,
            citation_f1=None,
            uncited_factual_claim_rate=None,
            citation_laundering_count=0,
            total_citations=0,
            valid_citations=0,
            total_factual_claims=0,
            uncited_factual_claims=0,
        )

    entails = entailment_fn or _deterministic_entails
    by_rank = {c.rank: c for c in retrieved_chunks}

    total_citations = 0
    valid_citations = 0
    supported_individual_citations = 0
    cited_claims_evaluated = 0
    cited_claims_entailed = 0
    laundering_count = 0
    total_factual = 0
    uncited_factual = 0
    claim_audits: list[ClaimAudit] = []

    for sent in sentences:
        is_factual = _is_factual_sentence(sent)
        raw_refs, resolved_ranks, invalid_refs = _resolve_citations(sent, retrieved_chunks)
        total_citations += len(raw_refs)
        valid_citations += len(raw_refs) - len(invalid_refs)

        if is_factual:
            total_factual += 1
            if not raw_refs:
                uncited_factual += 1

        entailed_by_cited: bool | None = None
        entailed_by_other = False

        if raw_refs:
            cited_claims_evaluated += 1
            if resolved_ranks:
                per_rank_support = [entails(sent, by_rank[r].text) for r in resolved_ranks if r in by_rank]
                supported_individual_citations += sum(1 for ok in per_rank_support if ok)
                cited_text = "\n".join(by_rank[r].text for r in resolved_ranks if r in by_rank)
                entailed_by_cited = any(per_rank_support) or entails(sent, cited_text)
            else:
                entailed_by_cited = False

            if entailed_by_cited:
                cited_claims_entailed += 1
            elif resolved_ranks:
                # Citation laundering: cited valid chunk(s) do NOT entail the claim,
                # while some OTHER uncited chunk in the retrieved pool actually does.
                other_chunks = [c for c in retrieved_chunks if c.rank not in resolved_ranks]
                if any(entails(sent, oc.text) for oc in other_chunks):
                    entailed_by_other = True
                    laundering_count += 1

        claim_audits.append(
            ClaimAudit(
                sentence=sent,
                cited_refs=raw_refs,
                resolved_chunk_ranks=resolved_ranks,
                invalid_refs=invalid_refs,
                entailed_by_cited=entailed_by_cited,
                entailed_by_other_chunk=entailed_by_other,
                is_factual=is_factual,
            )
        )

    validity_rate = round(valid_citations / total_citations, 4) if total_citations > 0 else None
    entailment_rate = (
        round(cited_claims_entailed / cited_claims_evaluated, 4)
        if cited_claims_evaluated > 0
        else None
    )
    cit_precision = (
        round(supported_individual_citations / total_citations, 4)
        if total_citations > 0
        else None
    )
    cit_f1: float | None = None
    if cit_precision is not None and entailment_rate is not None:
        cit_f1 = (
            round(2 * cit_precision * entailment_rate / (cit_precision + entailment_rate), 4)
            if (cit_precision + entailment_rate) > 0
            else 0.0
        )
    uncited_rate = round(uncited_factual / total_factual, 4) if total_factual > 0 else None

    return CitationAuditResult(
        citation_validity_rate=validity_rate,
        targeted_entailment_rate=entailment_rate,
        citation_precision=cit_precision,
        citation_f1=cit_f1,
        uncited_factual_claim_rate=uncited_rate,
        citation_laundering_count=laundering_count,
        total_citations=total_citations,
        valid_citations=valid_citations,
        total_factual_claims=total_factual,
        uncited_factual_claims=uncited_factual,
        claims=claim_audits,
    )
