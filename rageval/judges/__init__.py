"""Cross-family large-LLM judge harness, anti-self-preference guard, dual-judge consensus, and position-bias audit."""

from rageval.judges.base import (
    JudgeClient,
    JudgeResponse,
    JudgeTelemetry,
    check_self_preference,
    detect_model_family,
    extract_json_object,
)
from rageval.judges.consensus import (
    ConsensusReport,
    DualJudgeConsensus,
    PositionBiasAuditor,
    PositionBiasReport,
    cohens_kappa,
    spearman_rho,
)
from rageval.judges.mock import MockJudgeClient
from rageval.judges.openai_compat import OpenAICompatJudgeClient

__all__ = [
    "JudgeClient",
    "JudgeResponse",
    "JudgeTelemetry",
    "detect_model_family",
    "check_self_preference",
    "extract_json_object",
    "OpenAICompatJudgeClient",
    "DualJudgeConsensus",
    "ConsensusReport",
    "PositionBiasAuditor",
    "PositionBiasReport",
    "cohens_kappa",
    "spearman_rho",
    "MockJudgeClient",
]
