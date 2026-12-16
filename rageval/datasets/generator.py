"""Offline Synthetic Multi-Hop, Comparative, and Reasoning QA Generator.

Generates frozen JSONL datasets with SHA-256 hashes from a `corpus/` folder so every
RAG pipeline is benchmarked on identical questions.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

from rageval.datasets.loader import save_frozen_dataset
from rageval.judges.base import JudgeClient
from rageval.schemas import EvalCase

SYNTHETIC_QA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "reference_answer": {"type": "string"},
        "gold_substrings": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["question", "reference_answer"],
}


def _load_corpus_paragraphs(corpus_dir: Path) -> list[tuple[str, str]]:
    paragraphs: list[tuple[str, str]] = []
    for path in sorted(corpus_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            for para in text.split("\n\n"):
                clean = para.strip()
                if len(clean) >= 60:
                    paragraphs.append((path.name, clean))
    return paragraphs


def generate_synthetic_multihop_dataset(
    corpus_dir: Path | str,
    output_path: Path | str,
    *,
    judge: JudgeClient | None = None,
    max_cases: int = 10,
) -> tuple[list[EvalCase], str]:
    """Generate multi-hop, comparative, and reasoning QA cases from `corpus_dir` and freeze as JSONL.

    If `judge` is provided, uses the LLM to synthesize natural multi-hop / comparative questions.
    Otherwise falls back to deterministic template synthesis for offline/CI usage.
    """
    corpus_path = Path(corpus_dir)
    paragraphs = _load_corpus_paragraphs(corpus_path)
    cases: list[EvalCase] = []

    pairs = list(itertools.combinations(paragraphs, 2))
    # Prefer cross-document pairs first for true multi-hop synthesis
    pairs.sort(key=lambda p: (p[0][0] == p[1][0], p[0][0], p[1][0]))

    modes = ["multi_hop", "comparative", "reasoning"]
    for idx, ((src_a, text_a), (src_b, text_b)) in enumerate(pairs[:max_cases], start=1):
        mode = modes[(idx - 1) % len(modes)]
        case_id = f"syn_{mode}_{idx:03d}"

        if judge is not None:
            prompt = (
                f"Create one {mode} evaluation question that requires combining BOTH passages below.\n"
                f"Return JSON with keys: question, reference_answer, gold_substrings (list of 2 short exact phrases).\n\n"
                f"Passage A ({src_a}):\n{text_a[:800]}\n\n"
                f"Passage B ({src_b}):\n{text_b[:800]}\n"
            )
            resp = judge.judge_json(prompt, json_schema=SYNTHETIC_QA_SCHEMA)
            if resp.ok and resp.data:
                cases.append(
                    EvalCase(
                        case_id=case_id,
                        question=str(resp.data["question"]),
                        track=mode,
                        reference_answer=str(resp.data["reference_answer"]),
                        gold_sources=sorted({src_a, src_b}),
                        gold_substrings=[str(s) for s in (resp.data.get("gold_substrings") or [])],
                        metadata={"synthetic": True, "mode": mode},
                    )
                )
                continue

        # Deterministic offline synthesis fallback
        lead_a = text_a.split(".")[0].strip()
        lead_b = text_b.split(".")[0].strip()
        question = (
            f"Compare and synthesize the key requirements stated in {src_a} and {src_b} "
            f"regarding: '{lead_a[:60]}' vs '{lead_b[:60]}'."
        )
        reference = f"{lead_a}. Additionally, {lead_b}."
        cases.append(
            EvalCase(
                case_id=case_id,
                question=question,
                track=mode,
                reference_answer=reference,
                gold_sources=sorted({src_a, src_b}),
                gold_substrings=[lead_a[:40], lead_b[:40]],
                metadata={"synthetic": True, "mode": mode},
            )
        )

    _, digest = save_frozen_dataset(cases, output_path)
    return cases, digest
