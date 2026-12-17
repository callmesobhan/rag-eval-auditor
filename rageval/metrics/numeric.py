"""Layer C — Deterministic Numeric, Unit, & Equation Verifier.

Catches 1-digit errors (e.g., 46 Gy vs 45 Gy) and 10x/100x unit slips (e.g., 450 cGy vs 45 Gy)
that semantic-similarity or LLM-only RAGAS faithfulness frequently misses.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from rageval.schemas import RetrievedChunk

# Unit -> (dimension, canonical_unit, multiplier_to_canonical)
UNIT_CONVERSIONS: dict[str, tuple[str, str, float]] = {
    # Absorbed dose
    "gy": ("dose", "Gy", 1.0),
    "cgy": ("dose", "Gy", 0.01),
    "mgy": ("dose", "Gy", 0.001),
    "gy/fx": ("dose_per_fx", "Gy/fx", 1.0),
    "gy/fraction": ("dose_per_fx", "Gy/fx", 1.0),
    "gy per fraction": ("dose_per_fx", "Gy/fx", 1.0),
    "gy per fx": ("dose_per_fx", "Gy/fx", 1.0),
    "cgy/fx": ("dose_per_fx", "Gy/fx", 0.01),
    "cgy/fraction": ("dose_per_fx", "Gy/fx", 0.01),
    "cgy per fraction": ("dose_per_fx", "Gy/fx", 0.01),
    "cgy per fx": ("dose_per_fx", "Gy/fx", 0.01),
    "mgy/fx": ("dose_per_fx", "Gy/fx", 0.001),
    "mgy/fraction": ("dose_per_fx", "Gy/fx", 0.001),
    "mgy per fraction": ("dose_per_fx", "Gy/fx", 0.001),
    "mgy per fx": ("dose_per_fx", "Gy/fx", 0.001),
    # Radioactivity
    "gbq": ("activity", "GBq", 1.0),
    "mbq": ("activity", "GBq", 0.001),
    "kbq": ("activity", "GBq", 1e-6),
    "bq": ("activity", "GBq", 1e-9),
    "mci": ("activity", "GBq", 0.037),
    # Mass
    "kg": ("mass", "g", 1000.0),
    "g": ("mass", "g", 1.0),
    "mg": ("mass", "g", 0.001),
    "mcg": ("mass", "g", 1e-6),
    "ug": ("mass", "g", 1e-6),
    "μg": ("mass", "g", 1e-6),
    # Flow / Renal clearance
    "ml/min": ("flow", "mL/min", 1.0),
    "ml/min/1.73m2": ("flow", "mL/min", 1.0),
    # Volume
    "l": ("volume", "mL", 1000.0),
    "ml": ("volume", "mL", 1.0),
    # Length
    "m": ("length", "mm", 1000.0),
    "cm": ("length", "mm", 10.0),
    "mm": ("length", "mm", 1.0),
    # Time
    "days": ("time", "h", 24.0),
    "day": ("time", "h", 24.0),
    "d": ("time", "h", 24.0),
    "hours": ("time", "h", 1.0),
    "hour": ("time", "h", 1.0),
    "hrs": ("time", "h", 1.0),
    "hr": ("time", "h", 1.0),
    "h": ("time", "h", 1.0),
    "min": ("time", "h", 1.0 / 60.0),
    "minutes": ("time", "h", 1.0 / 60.0),
    # Ratio / Percentage
    "%": ("ratio", "ratio", 0.01),
    # Temperature
    "k": ("temperature", "K", 1.0),
    # Energy
    "mev": ("energy", "MeV", 1.0),
    "kev": ("energy", "MeV", 0.001),
}

# Longer unit strings must come first in regex alternation; allow flexible whitespace in multi-word units
_SORTED_UNITS = sorted(UNIT_CONVERSIONS.keys(), key=len, reverse=True)
_UNIT_ALT = "|".join(re.escape(u).replace(r"\ ", r"\s+") for u in _SORTED_UNITS)

QUANTITY_RE = re.compile(
    rf"(?<![A-Za-z0-9_])"
    rf"(?P<value>\d+(?:,\d{{3}})*(?:\.\d+)?)"
    rf"\s*"
    rf"(?P<unit>{_UNIT_ALT})"
    rf"(?![A-Za-z0-9_/])",
    re.IGNORECASE,
)

# Also capture unitless decimals in ratio contexts (e.g., "ratio 0.25", "α/β = 3.0")
RATIO_DECIMAL_RE = re.compile(
    r"\b(?:ratio|fraction|threshold|probability|alpha/beta|α/β)\s*(?:=|of|is)?\s*(?P<value>0\.\d+)\b",
    re.IGNORECASE,
)

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "may", "should", "must", "than",
    "per", "total", "mean", "max", "min", "dose", "limit", "value", "about",
    "approximately", "around", "equal", "less", "more", "over", "under",
}


@dataclass
class NumericQuantity:
    """Extracted numeric quantity normalized to canonical SI/clinical units."""

    value: float
    unit: str
    canonical_value: float
    canonical_unit: str
    dimension: str
    entity_context: str
    raw_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NumericAuditResult:
    """Result of deterministic numeric, unit, and equation verification."""

    numeric_fidelity_rate: float | None
    hard_numeric_contradiction_count: int
    total_answer_quantities: int
    supported_quantities: int
    contradictions: list[dict[str, Any]] = field(default_factory=list)
    unsupported: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_quantity(value: float, unit: str) -> tuple[float, str, str]:
    """Normalize `(value, unit)` into `(canonical_value, canonical_unit, dimension)`."""
    key = re.sub(r"\s+", " ", unit.strip().lower())
    if key not in UNIT_CONVERSIONS:
        return (value, unit.strip(), "unknown")
    dimension, canonical_unit, factor = UNIT_CONVERSIONS[key]
    return (value * factor, canonical_unit, dimension)


def _extract_entity_context(text: str, start: int, end: int, window: int = 48) -> str:
    lo = max(0, start - window)
    hi = min(len(text), end + window)
    snippet = text[lo:hi].lower()
    tokens = re.findall(r"[a-z][a-z0-9_-]{2,}", snippet)
    filtered = [t for t in tokens if t not in _STOPWORDS and t not in UNIT_CONVERSIONS]
    return " ".join(dict.fromkeys(filtered[:8]))


def extract_quantities(text: str) -> list[NumericQuantity]:
    """Extract all `(value, unit, entity_context)` tuples from text."""
    if not text:
        return []
    found: list[NumericQuantity] = []
    for match in QUANTITY_RE.finditer(text):
        raw_val = match.group("value").replace(",", "")
        unit = match.group("unit")
        # Avoid matching single-letter 'm', 'g', 'h', 'd', 'l', 'k' inside citations or labels like "p. 4"
        try:
            val = float(raw_val)
        except ValueError:
            continue
        c_val, c_unit, dim = normalize_quantity(val, unit)
        ctx = _extract_entity_context(text, match.start(), match.end())
        found.append(
            NumericQuantity(
                value=val,
                unit=unit,
                canonical_value=c_val,
                canonical_unit=c_unit,
                dimension=dim,
                entity_context=ctx,
                raw_text=match.group(0),
            )
        )
    for match in RATIO_DECIMAL_RE.finditer(text):
        val = float(match.group("value"))
        ctx = _extract_entity_context(text, match.start(), match.end())
        found.append(
            NumericQuantity(
                value=val,
                unit="decimal",
                canonical_value=val,
                canonical_unit="ratio",
                dimension="ratio",
                entity_context=ctx,
                raw_text=match.group(0),
            )
        )
    return found


_COMPATIBLE_DOSE_DIMS = {"dose", "dose_per_fx"}

_REFUTATION_RE = re.compile(
    r"\b(?:incorrect|false|wrong|inaccurate|untrue|erroneous|misleading|"
    r"refute[ds]?|contradict[s]?|not\s+(?:the\s+)?(?:limit|constraint|correct|true|supported)|"
    r"instead\s+of|rather\s+than|does\s+not\s+support|discrepancy)\b",
    re.IGNORECASE,
)


def _is_refuted_in_answer(answer: str, q: NumericQuantity) -> bool:
    """Return True if `q.raw_text` appears inside a sentence/clause that explicitly refutes it."""
    if not answer or not q.raw_text:
        return False
    for match in re.finditer(re.escape(q.raw_text), answer, re.IGNORECASE):
        # Extract the enclosing sentence (between sentence-ending punctuation or string bounds)
        lo = max(answer.rfind(".", 0, match.start()), answer.rfind("\n", 0, match.start()))
        lo = 0 if lo < 0 else lo + 1
        hi_dot = answer.find(".", match.end())
        hi_nl = answer.find("\n", match.end())
        candidates = [x for x in (hi_dot, hi_nl) if x >= 0]
        hi = min(candidates) if candidates else len(answer)
        sentence = answer[lo:hi]
        if _REFUTATION_RE.search(sentence):
            return True
    return False


def _quantities_match(a: NumericQuantity, b: NumericQuantity, rel_tol: float = 0.01) -> bool:
    if a.dimension != b.dimension:
        return False
    return math.isclose(a.canonical_value, b.canonical_value, rel_tol=rel_tol, abs_tol=1e-6)


def _exact_dose_value_match(a: NumericQuantity, b: NumericQuantity, rel_tol: float = 0.01) -> bool:
    """Allow an exact numeric match between `dose` and `dose_per_fx` (e.g. `18 Gy` vs `18 Gy/fx`)."""
    if a.dimension not in _COMPATIBLE_DOSE_DIMS or b.dimension not in _COMPATIBLE_DOSE_DIMS:
        return False
    return math.isclose(a.canonical_value, b.canonical_value, rel_tol=rel_tol, abs_tol=1e-6)


def _entity_overlap(ctx_a: str, ctx_b: str) -> float:
    toks_a = set(ctx_a.split())
    toks_b = set(ctx_b.split())
    if not toks_a or not toks_b:
        return 0.0
    return len(toks_a & toks_b) / max(1, min(len(toks_a), len(toks_b)))


def audit_numeric_fidelity(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    *,
    citations_used: list[int] | None = None,
    reference_answer: str | None = None,
    refuted_traps: list[str] | None = None,
    rel_tol: float = 0.01,
) -> NumericAuditResult:
    """Verify every numeric+unit quantity in `answer` against cited chunks and optional reference."""
    ans_quantities = extract_quantities(answer)
    if not ans_quantities:
        return NumericAuditResult(
            numeric_fidelity_rate=None,
            hard_numeric_contradiction_count=0,
            total_answer_quantities=0,
            supported_quantities=0,
        )

    # Build evidence pool: prioritize cited chunks, fallback to all retrieved chunks
    cited_pool: list[RetrievedChunk] = []
    if citations_used:
        chunk_by_rank = {c.rank: c for c in retrieved_chunks}
        for idx in citations_used:
            if idx in chunk_by_rank:
                cited_pool.append(chunk_by_rank[idx])
    evidence_chunks = cited_pool if cited_pool else retrieved_chunks

    evidence_quantities: list[NumericQuantity] = []
    for chunk in evidence_chunks:
        evidence_quantities.extend(extract_quantities(chunk.text))
    all_retrieved_quantities: list[NumericQuantity] = []
    for chunk in retrieved_chunks:
        all_retrieved_quantities.extend(extract_quantities(chunk.text))
    ref_quantities = extract_quantities(reference_answer) if reference_answer else []
    verification_pool = evidence_quantities + ref_quantities
    broad_pool = verification_pool + all_retrieved_quantities

    trap_quantities: list[NumericQuantity] = []
    for trap in refuted_traps or []:
        trap_quantities.extend(extract_quantities(str(trap)))

    # Identify which dimensions already have a verified/supported quantity in the answer
    supported_dims: set[str] = set()
    for q in ans_quantities:
        if any(
            _quantities_match(q, ev, rel_tol=rel_tol) or _exact_dose_value_match(q, ev, rel_tol=rel_tol)
            for ev in broad_pool
        ):
            supported_dims.add(q.dimension)

    supported = 0
    evaluated_count = 0
    contradictions: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []

    for q in ans_quantities:
        if any(
            _quantities_match(q, ev, rel_tol=rel_tol) or _exact_dose_value_match(q, ev, rel_tol=rel_tol)
            for ev in verification_pool
        ):
            supported += 1
            evaluated_count += 1
            continue
        # Before flagging a contradiction against a different quantity in the same sentence,
        # check if the exact numeric quantity is supported anywhere in the retrieved chunks.
        if any(
            _quantities_match(q, ev, rel_tol=rel_tol) or _exact_dose_value_match(q, ev, rel_tol=rel_tol)
            for ev in broad_pool
        ):
            supported += 1
            evaluated_count += 1
            continue

        # Exempt explicitly refuted/debunked false claims (e.g., "The claim of 90 Gy is incorrect; it is 45 Gy")
        matches_trap = any(_quantities_match(q, tq, rel_tol=rel_tol) for tq in trap_quantities)
        if _is_refuted_in_answer(answer, q) and (matches_trap or q.dimension in supported_dims):
            continue

        evaluated_count += 1

        # Check for hard numeric contradiction: same dimension (and overlapping context or only candidate)
        same_dim = [ev for ev in verification_pool if ev.dimension == q.dimension]
        best_conflict: NumericQuantity | None = None
        if same_dim:
            scored = sorted(
                same_dim,
                key=lambda ev: (
                    _entity_overlap(q.entity_context, ev.entity_context),
                    -abs(ev.canonical_value - q.canonical_value),
                ),
                reverse=True,
            )
            best_conflict = scored[0]

        if best_conflict is not None:
            contradictions.append(
                {
                    "answer_raw": q.raw_text,
                    "answer_canonical": f"{q.canonical_value:g} {q.canonical_unit}",
                    "evidence_raw": best_conflict.raw_text,
                    "evidence_canonical": f"{best_conflict.canonical_value:g} {best_conflict.canonical_unit}",
                    "dimension": q.dimension,
                    "entity_context": q.entity_context,
                }
            )
        else:
            unsupported.append(
                {
                    "answer_raw": q.raw_text,
                    "canonical": f"{q.canonical_value:g} {q.canonical_unit}",
                    "dimension": q.dimension,
                    "entity_context": q.entity_context,
                }
            )

    fidelity = round(supported / evaluated_count, 4) if evaluated_count > 0 else None
    return NumericAuditResult(
        numeric_fidelity_rate=fidelity,
        hard_numeric_contradiction_count=len(contradictions),
        total_answer_quantities=evaluated_count,
        supported_quantities=supported,
        contradictions=contradictions,
        unsupported=unsupported,
    )
