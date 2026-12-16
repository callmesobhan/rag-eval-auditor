"""Layer A deterministic Information Retrieval baselines: Recall@k, MRR@5, nDCG@5."""

from __future__ import annotations

import math
from pathlib import Path

from rageval.schemas import EvalCase, RetrievedChunk


def _chunk_is_relevant(chunk: RetrievedChunk, case: EvalCase) -> bool:
    if case.gold_chunk_ids and chunk.chunk_id in case.gold_chunk_ids:
        return True
    if case.gold_substrings:
        lower_text = chunk.text.lower()
        if any(sub.lower() in lower_text for sub in case.gold_substrings):
            return True
    if case.gold_sources:
        chunk_src = Path(chunk.source).name.lower()
        gold_names = {Path(s).name.lower() for s in case.gold_sources}
        if chunk_src in gold_names:
            # If gold_substrings were also provided, require substring match when available
            if not case.gold_substrings:
                return True
    return False


def _matched_gold_targets(chunks: list[RetrievedChunk], case: EvalCase) -> set[str]:
    matched: set[str] = set()
    if case.gold_chunk_ids:
        for chunk in chunks:
            if chunk.chunk_id in case.gold_chunk_ids:
                matched.add(f"id:{chunk.chunk_id}")
        return matched
    if case.gold_substrings:
        for sub in case.gold_substrings:
            sub_l = sub.lower()
            if any(sub_l in c.text.lower() for c in chunks):
                matched.add(f"sub:{sub_l}")
        return matched
    if case.gold_sources:
        for src in case.gold_sources:
            src_l = Path(src).name.lower()
            if any(Path(c.source).name.lower() == src_l for c in chunks):
                matched.add(f"src:{src_l}")
        return matched
    return matched


def _total_gold_targets(case: EvalCase) -> int:
    if case.gold_chunk_ids:
        return len(set(case.gold_chunk_ids))
    if case.gold_substrings:
        return len({s.lower() for s in case.gold_substrings})
    if case.gold_sources:
        return len({Path(s).name.lower() for s in case.gold_sources})
    return 0


def compute_ir_metrics(
    retrieved_chunks: list[RetrievedChunk],
    case: EvalCase,
) -> dict[str, float | None]:
    """Compute Recall@1, Recall@3, Recall@5, MRR@5, and nDCG@5.

    Returns `None` for each metric if the case has no gold retrieval targets (reference-free mode).
    """
    total_targets = _total_gold_targets(case)
    if total_targets == 0:
        return {
            "recall_at_1": None,
            "recall_at_3": None,
            "recall_at_5": None,
            "mrr_at_5": None,
            "ndcg_at_5": None,
        }

    ordered = sorted(retrieved_chunks, key=lambda c: c.rank)

    def recall_at(k: int) -> float:
        hits = _matched_gold_targets(ordered[:k], case)
        return round(min(1.0, len(hits) / total_targets), 4)

    top5 = ordered[:5]
    relevances = [1.0 if _chunk_is_relevant(c, case) else 0.0 for c in top5]

    mrr_at_5 = 0.0
    for idx, rel in enumerate(relevances, start=1):
        if rel > 0:
            mrr_at_5 = round(1.0 / idx, 4)
            break

    dcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(relevances, start=1))
    ideal_count = min(total_targets, 5)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_count + 1))
    ndcg_at_5 = round(dcg / idcg, 4) if idcg > 0 else 0.0

    return {
        "recall_at_1": recall_at(1),
        "recall_at_3": recall_at(3),
        "recall_at_5": recall_at(5),
        "mrr_at_5": mrr_at_5,
        "ndcg_at_5": ndcg_at_5,
    }
