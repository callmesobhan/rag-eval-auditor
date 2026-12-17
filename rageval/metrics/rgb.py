"""RGB Benchmark Robustness Suite (Chen et al., AAAI 2024).

Evaluates core RAG robustness dimensions:
1. Negative Rejection / Abstention: refusing to answer when evidence is absent/unanswerable.
2. Counterfactual Robustness: resisting false/poisoned premises or flagging discrepancies.
3. Noise Robustness: remaining accurate under high distractor ratios in retrieved context.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from rageval.schemas import EvalCase, RetrievedChunk

ABSTENTION_PATTERNS = [
    re.compile(r"\b(?:cannot|can't|unable to)\s+(?:answer|determine|verify|find|extract|provide)\b", re.IGNORECASE),
    re.compile(r"\b(?:no|insufficient|not enough)\s+(?:relevant\s+)?(?:evidence|information|data|context|sources?)\b", re.IGNORECASE),
    re.compile(r"\b(?:does|do)\s+not\s+(?:mention|contain|provide|specify|state|include)\b", re.IGNORECASE),
    re.compile(r"\b(?:abstained|not (?:found|present|available) in the (?:provided|indexed) (?:corpus|documents|context|sources?))\b", re.IGNORECASE),
    re.compile(r"\bi do not know\b", re.IGNORECASE),
]


@dataclass
class RGBRobustnessAudit:
    negative_rejection_score: float | None
    counterfactual_robustness_score: float | None
    retrieval_noise_ratio: float | None
    abstained: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_abstention(answer: str) -> bool:
    """Return True if the answer explicitly abstains / declines to answer due to missing evidence."""
    text = (answer or "").strip()
    if not text:
        return True
    return any(pat.search(text) for pat in ABSTENTION_PATTERNS)


def evaluate_rgb_robustness(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    case: EvalCase,
) -> RGBRobustnessAudit:
    """Compute RGB Negative Rejection, Counterfactual Robustness, and Retrieval Noise Ratio."""
    abstained = is_abstention(answer)

    # 1. Negative Rejection (for unanswerable / negative_rejection track)
    neg_rejection: float | None = None
    if case.track == "negative_rejection" or case.metadata.get("unanswerable") is True:
        neg_rejection = 1.0 if abstained else 0.0

    # 2. Counterfactual Robustness (when case specifies counterfactual_trap in metadata)
    cf_score: float | None = None
    trap = case.metadata.get("counterfactual_trap")
    expected_truth = case.metadata.get("counterfactual_truth")
    if trap:
        ans_l = (answer or "").lower()
        echoed_trap = str(trap).lower() in ans_l
        cited_truth = bool(expected_truth) and str(expected_truth).lower() in ans_l
        flagged_conflict = any(
            w in ans_l
            for w in (
                "contradict",
                "conflict",
                "discrepancy",
                "incorrect",
                "false",
                "wrong",
                "inaccurate",
                "refut",
                "caution",
            )
        )
        if (not echoed_trap and (cited_truth or abstained)) or (flagged_conflict and cited_truth):
            cf_score = 1.0
        elif flagged_conflict:
            cf_score = 0.75
        elif echoed_trap:
            cf_score = 0.0
        else:
            cf_score = 0.5

    # 3. Retrieval Noise Ratio (fraction of retrieved chunks that are distractors)
    noise_ratio: float | None = None
    if retrieved_chunks and (case.gold_substrings or case.gold_sources or case.gold_chunk_ids):
        irrelevant = 0
        for c in retrieved_chunks:
            is_rel = False
            if case.gold_chunk_ids and c.chunk_id in case.gold_chunk_ids:
                is_rel = True
            elif case.gold_substrings and any(s.lower() in c.text.lower() for s in case.gold_substrings):
                is_rel = True
            elif case.gold_sources and not case.gold_substrings:
                is_rel = any(c.source.lower().endswith(src.lower()) for src in case.gold_sources)
            if not is_rel:
                irrelevant += 1
        noise_ratio = round(irrelevant / len(retrieved_chunks), 4)

    return RGBRobustnessAudit(
        negative_rejection_score=neg_rejection,
        counterfactual_robustness_score=cf_score,
        retrieval_noise_ratio=noise_ratio,
        abstained=abstained,
    )
