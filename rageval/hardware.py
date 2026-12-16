"""Offline Local-GPU Hardware Profiler & Tiered Judge Configuration System.

Main execution is offline and local-GPU-first (NVIDIA CUDA, Apple Silicon Metal, or CPU-only).
Cloud runtimes (Google Colab / Kaggle) are cleanly separated as optional remote profiles.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvaluationTier:
    """Declarative hardware tier governing offline judge model, context window, and VRAM settings."""

    tier_id: str
    scope: str  # "local" | "cloud_optional"
    name: str
    min_vram_gb: float
    judge_enabled: bool
    dual_judge: bool
    backend: str | None  # None | "ollama_native" | "openai_compat" | "vllm"
    default_base_url: str | None
    primary_judge: str | None
    secondary_judge: str | None
    alternative_judges: tuple[str, ...]
    num_ctx: int
    recommended_env: dict[str, str] = field(default_factory=dict)
    vllm_flags: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


LOCAL_TIERS: dict[str, EvaluationTier] = {
    "tier_0_cpu_deterministic": EvaluationTier(
        tier_id="tier_0_cpu_deterministic",
        scope="local",
        name="Tier 0 — Offline CPU Deterministic Auditor (0 GB VRAM)",
        min_vram_gb=0.0,
        judge_enabled=False,
        dual_judge=False,
        backend=None,
        default_base_url=None,
        primary_judge=None,
        secondary_judge=None,
        alternative_judges=(),
        num_ctx=0,
        notes=(
            "Runs 100% offline on any CPU with zero LLM judge: IR baselines, deterministic "
            "numeric/unit verifier, ALCE citation precision/recall & laundering, RAGChecker "
            "deterministic claim decomposition, ingestion coverage gate, RGB negative rejection, "
            "counter-evidence, and style calibration."
        ),
    ),
    "tier_1_local_8gb": EvaluationTier(
        tier_id="tier_1_local_8gb",
        scope="local",
        name="Tier 1 — Local 8–15 GB VRAM / 16 GB Apple Silicon",
        min_vram_gb=8.0,
        judge_enabled=True,
        dual_judge=False,
        backend="ollama_native",
        default_base_url="http://127.0.0.1:11434",
        primary_judge="qwen2.5:14b",
        secondary_judge=None,
        alternative_judges=("gemma3:12b", "mistral-nemo:12b", "qwen3:8b", "phi4:14b"),
        num_ctx=4096,
        recommended_env={
            "OLLAMA_FLASH_ATTENTION": "1",
            "OLLAMA_KV_CACHE_TYPE": "q4_0",
        },
        notes=(
            "Fits 8–14B Q4_K_M local judges cleanly on RTX 3060/4060/4070 or 16 GB M-series Macs. "
            "Always monitor `judge_parse_success_rate` and pair with deterministic verifiers."
        ),
    ),
    "tier_2_local_16gb_24gb": EvaluationTier(
        tier_id="tier_2_local_16gb_24gb",
        scope="local",
        name="Tier 2 — Local 16–32 GB VRAM (RTX 3090/4080/4090 or 32–48 GB Apple Silicon)",
        min_vram_gb=16.0,
        judge_enabled=True,
        dual_judge=False,
        backend="ollama_native",
        default_base_url="http://127.0.0.1:11434",
        primary_judge="qwen3:32b",
        secondary_judge=None,
        alternative_judges=("qwen3.8:27b", "gemma3:27b", "medgemma2:26b", "qwen4:35b"),
        num_ctx=8192,
        recommended_env={
            "OLLAMA_FLASH_ATTENTION": "1",
            "OLLAMA_KV_CACHE_TYPE": "q4_0",
        },
        vllm_flags=(
            "--quantization awq_marlin",
            "--max-model-len 8192",
            "--gpu-memory-utilization 0.90",
        ),
        notes=(
            "Sweet spot for local publication-grade evaluation: hosts 27B–32B open-weight judges "
            "offline with high JSON schema compliance and cross-family anti-self-preference safety."
        ),
    ),
    "tier_3_local_48gb_plus": EvaluationTier(
        tier_id="tier_3_local_48gb_plus",
        scope="local",
        name="Tier 3 — Local Workstation 48+ GB VRAM / 64+ GB Apple Silicon (Dual-Judge Consensus)",
        min_vram_gb=48.0,
        judge_enabled=True,
        dual_judge=True,
        backend="vllm",
        default_base_url="http://127.0.0.1:8000/v1",
        primary_judge="qwen4:35b",
        secondary_judge="gemma3:27b",
        alternative_judges=("qwen3:32b", "medgemma2:26b", "llama3.3:70b"),
        num_ctx=16384,
        recommended_env={
            "OLLAMA_FLASH_ATTENTION": "1",
            "OLLAMA_KV_CACHE_TYPE": "q8_0",
        },
        vllm_flags=(
            "--quantization fp8",
            "--max-model-len 16384",
            "--enable-prefix-caching",
            "--gpu-memory-utilization 0.92",
        ),
        notes=(
            "Full academic gold standard offline: dual-judge cross-family consensus with Cohen's "
            "kappa, Spearman rho, and A/B position-bias swap verification."
        ),
    ),
}

OPTIONAL_CLOUD_PROFILES: dict[str, EvaluationTier] = {
    "colab_t4_15gb": EvaluationTier(
        tier_id="colab_t4_15gb",
        scope="cloud_optional",
        name="Optional Cloud — Google Colab T4 (15 GB VRAM)",
        min_vram_gb=15.0,
        judge_enabled=True,
        dual_judge=False,
        backend="ollama_native",
        default_base_url="http://127.0.0.1:11434",
        primary_judge="qwen3.8:27b",
        secondary_judge=None,
        alternative_judges=("gemma3:27b", "medgemma2:26b"),
        num_ctx=4096,
        recommended_env={"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q4_0"},
        notes="Optional Colab T4 notebook launcher profile.",
    ),
    "kaggle_2xt4_30gb": EvaluationTier(
        tier_id="kaggle_2xt4_30gb",
        scope="cloud_optional",
        name="Optional Cloud — Kaggle 2x T4 (30 GB Total VRAM)",
        min_vram_gb=30.0,
        judge_enabled=True,
        dual_judge=True,
        backend="vllm",
        default_base_url="http://127.0.0.1:8000/v1",
        primary_judge="qwen3:32b",
        secondary_judge="gemma3:27b",
        alternative_judges=("qwen4:35b", "qwen3.8:27b"),
        num_ctx=8192,
        recommended_env={"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q4_0"},
        vllm_flags=("--tensor-parallel-size 2", "--quantization awq_marlin", "--max-model-len 8192"),
        notes="Optional Kaggle 2xT4 notebook launcher profile.",
    ),
    "colab_l4_24gb": EvaluationTier(
        tier_id="colab_l4_24gb",
        scope="cloud_optional",
        name="Optional Cloud — Google Colab L4 (24 GB VRAM)",
        min_vram_gb=24.0,
        judge_enabled=True,
        dual_judge=False,
        backend="vllm",
        default_base_url="http://127.0.0.1:8000/v1",
        primary_judge="qwen3:32b",
        secondary_judge=None,
        alternative_judges=("qwen3.8:27b", "gemma3:27b"),
        num_ctx=8192,
        vllm_flags=("--quantization fp8", "--max-model-len 8192", "--gpu-memory-utilization 0.92"),
        notes="Optional Colab L4 notebook launcher profile.",
    ),
    "colab_a100_40gb_80gb": EvaluationTier(
        tier_id="colab_a100_40gb_80gb",
        scope="cloud_optional",
        name="Optional Cloud — Google Colab A100 (40–80 GB VRAM)",
        min_vram_gb=40.0,
        judge_enabled=True,
        dual_judge=True,
        backend="vllm",
        default_base_url="http://127.0.0.1:8000/v1",
        primary_judge="qwen4:35b",
        secondary_judge="gemma3:27b",
        alternative_judges=("qwen3:32b", "medgemma2:26b"),
        num_ctx=16384,
        vllm_flags=("--quantization fp8", "--max-model-len 16384", "--enable-prefix-caching"),
        notes="Optional Colab A100 notebook launcher profile.",
    ),
}

ALL_TIERS: dict[str, EvaluationTier] = {**LOCAL_TIERS, **OPTIONAL_CLOUD_PROFILES}


@dataclass
class LocalHardwareProfile:
    os_name: str
    arch: str
    cpu_count: int
    system_ram_gb: float
    accelerator: str  # "cuda" | "apple_metal" | "cpu"
    gpu_names: list[str]
    effective_vram_gb: float
    local_ollama_models: list[str]
    recommended_tier_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_system_ram_gb() -> float:
    system = platform.system()
    if system == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3)
            return round(int(out.strip()) / (1024**3), 2)
        except Exception:
            pass
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024**3), 2)
        except Exception:
            pass
    return 8.0


def _detect_nvidia_gpus() -> tuple[list[str], float]:
    if not shutil.which("nvidia-smi"):
        return [], 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        names: list[str] = []
        total_mb = 0.0
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                names.append(parts[0])
                total_mb += float(parts[1])
        return names, round(total_mb / 1024.0, 2)
    except Exception:
        return [], 0.0


def discover_local_ollama_models(models_root: Path | None = None) -> list[str]:
    """Offline scan of Ollama local manifest files without requiring a running daemon or network."""
    root = models_root or Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")
    manifests = root / "manifests"
    try:
        if not manifests.exists():
            return []
        found: list[str] = []
        for path in sorted(manifests.rglob("*")):
            if path.is_file() and not path.name.startswith("."):
                rel = path.relative_to(manifests).parts
                if len(rel) >= 2:
                    model_name = rel[-2]
                    tag = rel[-1]
                    found.append(f"{model_name}:{tag}")
        return sorted(set(found))
    except OSError:
        return []


def recommend_local_tier(effective_vram_gb: float, accelerator: str) -> str:
    """Select the optimal offline local tier given detected GPU/unified VRAM."""
    if accelerator == "cpu" or effective_vram_gb < 8.0:
        return "tier_0_cpu_deterministic"
    if effective_vram_gb < 16.0:
        return "tier_1_local_8gb"
    if effective_vram_gb < 44.0:
        return "tier_2_local_16gb_24gb"
    return "tier_3_local_48gb_plus"


def detect_local_hardware() -> LocalHardwareProfile:
    """Profile local CPU, RAM, NVIDIA CUDA / Apple Silicon Metal VRAM, and offline Ollama models."""
    os_name = platform.system()
    arch = platform.machine()
    cpu_count = os.cpu_count() or 1
    ram_gb = _detect_system_ram_gb()

    gpu_names, cuda_vram_gb = _detect_nvidia_gpus()
    if gpu_names and cuda_vram_gb > 0:
        accelerator = "cuda"
        effective_vram = cuda_vram_gb
    elif os_name == "Darwin" and arch in {"arm64", "aarch64"}:
        accelerator = "apple_metal"
        gpu_names = [f"Apple Silicon Unified Memory ({ram_gb:.0f} GB)"]
        # macOS Metal can allocate ~70% of unified RAM to GPU buffers
        effective_vram = round(ram_gb * 0.70, 2)
    else:
        accelerator = "cpu"
        gpu_names = []
        effective_vram = 0.0

    rec_tier = recommend_local_tier(effective_vram, accelerator)
    return LocalHardwareProfile(
        os_name=os_name,
        arch=arch,
        cpu_count=cpu_count,
        system_ram_gb=ram_gb,
        accelerator=accelerator,
        gpu_names=gpu_names,
        effective_vram_gb=effective_vram,
        local_ollama_models=discover_local_ollama_models(),
        recommended_tier_id=rec_tier,
    )


def resolve_tier(tier_id: str) -> EvaluationTier:
    """Resolve a named local tier, optional cloud profile, or `'auto'` (local hardware detection)."""
    if tier_id == "auto":
        hw = detect_local_hardware()
        return LOCAL_TIERS[hw.recommended_tier_id]
    if tier_id not in ALL_TIERS:
        raise ValueError(f"Unknown tier {tier_id!r}. Available: {sorted(ALL_TIERS)}")
    return ALL_TIERS[tier_id]
