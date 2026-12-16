"""Layer A — Core RAGAS Metrics Bridge (with Reference-Free Mode & Cross-Family Judge Support)."""

from __future__ import annotations

from typing import Any

from rageval.judges.base import JudgeClient
from rageval.judges.consensus import DualJudgeConsensus
from rageval.schemas import EvalCase, RAGResponse

SCORE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "rationale": {"type": "string"},
    },
    "required": ["score"],
}

SYSTEM_PROMPT = (
    "You are an impartial scientific RAG auditor. Respond ONLY with a valid JSON object "
    'containing {"score": <float between 0.0 and 1.0>, "rationale": "<concise reason>"}.'
)


def _format_contexts(response: RAGResponse, max_chars_per_chunk: int = 1200) -> str:
    if not response.retrieved_chunks:
        return "(no chunks retrieved)"
    lines = []
    for c in response.retrieved_chunks:
        text = c.text[:max_chars_per_chunk]
        lines.append(f"[{c.rank}] ({c.source}, p.{c.page or '?'}) {text}")
    return "\n".join(lines)


def _score_with_judge(
    judge: JudgeClient | DualJudgeConsensus,
    prompt: str,
) -> float | None:
    if isinstance(judge, DualJudgeConsensus):
        score, _, _ = judge.judge_score(
            prompt,
            score_key="score",
            json_schema=SCORE_SCHEMA,
            system_prompt=SYSTEM_PROMPT,
        )
        return score
    resp = judge.judge_json(prompt, json_schema=SCORE_SCHEMA, system_prompt=SYSTEM_PROMPT)
    if not resp.ok or not resp.data or "score" not in resp.data:
        return None
    try:
        return round(max(0.0, min(1.0, float(resp.data["score"]))), 4)
    except (TypeError, ValueError):
        return None


def compute_ragas_metrics(
    case: EvalCase,
    response: RAGResponse,
    judge: JudgeClient | DualJudgeConsensus | None,
    *,
    reference_free: bool = False,
) -> dict[str, float | None]:
    """Compute core RAGAS metrics via the configured cross-family judge or dual-judge consensus.

    Metrics:
    - `faithfulness` (always computed when a judge is provided)
    - `answer_relevancy` (always computed when a judge is provided)
    - `context_precision` (always computed when a judge is provided)
    - `context_recall` (computed when `reference_answer` exists and `reference_free=False`)
    - `answer_correctness` (computed when `reference_answer` exists and `reference_free=False`)
    """
    if judge is None:
        return {
            "context_precision": None,
            "context_recall": None,
            "faithfulness": None,
            "answer_relevancy": None,
            "answer_correctness": None,
        }

    ctx_block = _format_contexts(response)
    has_ref = bool(case.reference_answer) and not reference_free

    faithfulness_prompt = (
        f"Evaluate FAITHFULNESS (0.0 to 1.0): fraction of claims in the Answer strictly "
        f"supported by the Retrieved Contexts.\n\n"
        f"Question: {case.question}\n\n"
        f"Retrieved Contexts:\n{ctx_block}\n\n"
        f"Answer:\n{response.answer}\n"
    )
    relevancy_prompt = (
        f"Evaluate ANSWER RELEVANCY (0.0 to 1.0): how directly and completely the Answer "
        f"addresses the Question without off-topic filler.\n\n"
        f"Question: {case.question}\n\n"
        f"Answer:\n{response.answer}\n"
    )
    precision_prompt = (
        f"Evaluate CONTEXT PRECISION (0.0 to 1.0): whether the most relevant chunks for "
        f"answering the Question are ranked at the top of Retrieved Contexts.\n\n"
        f"Question: {case.question}\n\n"
        f"Retrieved Contexts:\n{ctx_block}\n"
    )

    metrics: dict[str, float | None] = {
        "context_precision": _score_with_judge(judge, precision_prompt),
        "context_recall": None,
        "faithfulness": _score_with_judge(judge, faithfulness_prompt),
        "answer_relevancy": _score_with_judge(judge, relevancy_prompt),
        "answer_correctness": None,
    }

    if has_ref and case.reference_answer:
        recall_prompt = (
            f"Evaluate CONTEXT RECALL (0.0 to 1.0): fraction of key facts in the Reference Answer "
            f"that are attributable to the Retrieved Contexts.\n\n"
            f"Question: {case.question}\n\n"
            f"Reference Answer:\n{case.reference_answer}\n\n"
            f"Retrieved Contexts:\n{ctx_block}\n"
        )
        correctness_prompt = (
            f"Evaluate ANSWER CORRECTNESS (0.0 to 1.0): factual and numerical agreement between "
            f"the Answer and the Reference Answer.\n\n"
            f"Question: {case.question}\n\n"
            f"Reference Answer:\n{case.reference_answer}\n\n"
            f"Answer:\n{response.answer}\n"
        )
        metrics["context_recall"] = _score_with_judge(judge, recall_prompt)
        metrics["answer_correctness"] = _score_with_judge(judge, correctness_prompt)

    return metrics
