# `rag-eval-auditor`

**Standalone, offline local-GPU-first, academically defensible one-stop shop for evaluating, diagnosing, and A/B-auditing ANY Retrieval-Augmented Generation (RAG) pipeline.**

Synthesizes the strengths of **RAGAS**, **ARES (Prediction-Powered Inference)**, **RAGChecker (claim-level retriever vs. generator diagnostics)**, **RGB (negative rejection, noise & counterfactual robustness)**, and **ALCE (citation precision/recall)** while adding deterministic numeric/unit verification, corpus ingestion coverage gating, cross-family judge bias controls, and local hardware-tiered execution.

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for the full literature comparison matrix and mathematical formulations.

---

## Key Design Principles

1. **100% Standalone & Adapter-Decoupled**: Core `rageval` has zero dependency on any specific RAG repository. Plug in any Python callable (`GenericCallableAdapter`) or HTTP/OpenAI-compatible endpoint (`OpenAICompatRAGAdapter`) in <30 lines. Optional contrib adapters for external repositories (e.g., `Pure-RAG`, `evidencetrace-rag`) live under `rageval.adapters.contrib` and are loaded lazily only if you opt in.
2. **Offline Local-GPU-First with Hardware Tiers**: Automatically profiles your local NVIDIA CUDA GPU, Apple Silicon Metal unified memory, or CPU (`rageval hardware`) and selects the matching offline tier (`--tier auto` or explicit tier ID). Google Colab and Kaggle notebooks are provided as **optional** remote GPU launchers.
3. **Academically Defensible Statistics**: Paired bootstrap 95% CIs, paired permutation tests, Wilcoxon signed-rank tests, ARES Prediction-Powered Inference (PPI) human-calibrated CIs, dual-judge Cohen's κ / Spearman ρ, and swap-order position-bias auditing.

---

## Offline Local Hardware Tier System

Run `rageval hardware` to auto-detect your machine and recommended tier, or pass `--tier <id>` to `rageval run`:

| Tier ID | Hardware Target | Execution Mode | Default Local Judge(s) |
| --- | --- | --- | --- |
| `tier_0_cpu_deterministic` | Any CPU (0 GB VRAM) | 100% deterministic offline | None (IR, Numeric/Unit, ALCE Citations, RAGChecker Claims, Ingestion Gate, RGB, Counter-Evidence & Style) |
| `tier_1_local_8gb` | 8–15 GB VRAM / 16 GB Apple Silicon | Local Ollama Q4_K_M (`num_ctx=4096`) | `qwen2.5:14b` (alt: `gemma3:12b`, `mistral-nemo:12b`) |
| `tier_2_local_16gb_24gb` | 16–32 GB VRAM (RTX 3090/4080/4090, 32–48 GB Apple Silicon) | Local Ollama / vLLM AWQ (`num_ctx=8192`) | `qwen3:32b` (alt: `qwen3.8:27b`, `gemma3:27b`, `medgemma2:26b`) |
| `tier_3_local_48gb_plus` | 48+ GB VRAM / 64+ GB Apple Silicon | Local vLLM FP8 Dual-Judge (`num_ctx=16384`) | `qwen4:35b` + `gemma3:27b` consensus |

*Optional Cloud Profiles* (`colab_t4_15gb`, `colab_l4_24gb`, `colab_a100_40gb_80gb`, `kaggle_2xt4_30gb`) are available in [configs/local_tiers.yaml](configs/local_tiers.yaml) and [notebooks/](notebooks/).

---

## Quickstart CLI

```bash
pip install -e ".[dev]"

# 1. Detect local GPU/VRAM/Apple Silicon and recommended offline tier
rageval hardware

# 2. Audit a corpus for silent PDF blind spots (Layer E)
rageval audit-corpus --corpus datasets/corpus

# 3. Run an offline benchmark (auto-detecting local tier, or explicit --tier)
rageval run --config configs/compare.yaml --tier tier_0_cpu_deterministic --run-id local_v1

# 4. Run in reference-free mode (auditing real exported Q&A logs)
rageval run --config configs/compare.yaml --reference-free

# 5. Generate a frozen synthetic multi-hop QA dataset with SHA-256 hash
rageval generate-dataset --corpus datasets/corpus --output datasets/my_multihop.jsonl

# 6. Inspect all local tiers and optional cloud profiles
rageval profiles
```

---

## Plug In Any RAG Pipeline in <30 Lines

```python
from pathlib import Path
from rageval.adapters import GenericCallableAdapter
from rageval.datasets import load_dataset
from rageval.judges import OpenAICompatJudgeClient
from rageval.report import write_reports
from rageval.runner import BenchmarkRunner

def my_rag_query(question: str, *, style="standard", length="balanced", top_k=6, **kwargs):
    return {
        "answer": "Spinal cord Dmax is 45 Gy [1].",
        "retrieved_chunks": [
            {"rank": 1, "chunk_id": "c1", "source": "dosimetry.md", "page": 1, "text": "Spinal cord Dmax constraint is 45 Gy."}
        ],
        "model_info": {"generator": "llama3.3:8b"},
    }

adapter = GenericCallableAdapter("my-custom-rag", query_fn=my_rag_query)
cases, sha = load_dataset("datasets/starter_medical_physics_and_general.jsonl")
judge = OpenAICompatJudgeClient(model="qwen3:32b", base_url="http://127.0.0.1:11434/v1")

result = BenchmarkRunner(judge=judge).run(
    adapters=[adapter], cases=cases, corpus_dir=Path("datasets/corpus"), dataset_sha256=sha
)
write_reports(result, Path("runs") / result.run_id)
```

### Optional Contrib Adapters (External Repos)
If you also want to evaluate external repositories alongside your own pipelines:
```python
from rageval.adapters.contrib import EvidenceTraceAdapter, PureRAGAdapter
```
Or reference `adapter: pure_rag` / `adapter: evidencetrace` in your YAML config (loaded lazily on demand).

---

## Optional Cloud Notebooks
- Google Colab: [notebooks/run_benchmark_colab.ipynb](notebooks/run_benchmark_colab.ipynb)
- Kaggle 2×T4: [notebooks/run_benchmark_kaggle.ipynb](notebooks/run_benchmark_kaggle.ipynb)
- Zero credentials stored anywhere; `HF_TOKEN` and `OPENAI_API_KEY` are read strictly from environment variables.

## Running Tests
```bash
pytest
```
