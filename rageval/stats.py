"""Statistical comparison engine: paired bootstrap 95% CI, permutation & Wilcoxon tests, latency."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any

from rageval.schemas import EvalRecord


@dataclass
class PairwiseMetricComparison:
    metric: str
    pipeline_a: str
    pipeline_b: str
    n_paired: int
    mean_a: float
    mean_b: float
    mean_diff_b_minus_a: float
    ci95_low: float
    ci95_high: float
    permutation_p_value: float
    wilcoxon_p_value: float | None
    significant_at_05: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def percentile(values: list[float], p: float) -> float | None:
    """Compute linear-interpolated percentile `p` in `[0, 100]`."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 2)
    rank = (p / 100.0) * (len(s) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(s[lo], 2)
    frac = rank - lo
    return round(s[lo] + frac * (s[hi] - s[lo]), 2)


def summarize_latency(latencies_ms: list[float]) -> dict[str, float | None]:
    if not latencies_ms:
        return {"p50_ms": None, "p95_ms": None, "mean_ms": None}
    return {
        "p50_ms": percentile(latencies_ms, 50.0),
        "p95_ms": percentile(latencies_ms, 95.0),
        "mean_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
    }


def paired_bootstrap_ci(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return `(mean_diff, ci_low, ci_high)` for paired differences `(b - a)`."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("scores_a and scores_b must be non-empty and equal length")
    diffs = [b - a for a, b in zip(scores_a, scores_b)]
    n = len(diffs)
    observed = sum(diffs) / n
    if n == 1:
        return (round(observed, 4), round(observed, 4), round(observed, 4))

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot_means.append(sample_sum / n)
    boot_means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_resamples)))
    hi_idx = min(n_resamples - 1, int(math.floor((1.0 - alpha / 2.0) * n_resamples)))
    return (round(observed, 4), round(boot_means[lo_idx], 4), round(boot_means[hi_idx], 4))


def paired_permutation_pvalue(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_resamples: int = 4000,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip permutation test p-value for `(b - a)`."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("scores_a and scores_b must be non-empty and equal length")
    diffs = [b - a for a, b in zip(scores_a, scores_b)]
    n = len(diffs)
    observed = abs(sum(diffs) / n)
    if math.isclose(observed, 0.0, abs_tol=1e-12):
        return 1.0

    # Exact enumeration for small n <= 12
    if n <= 12:
        total = 1 << n
        extreme = 0
        for mask in range(total):
            s = 0.0
            for i in range(n):
                s += diffs[i] if (mask & (1 << i)) else -diffs[i]
            if abs(s / n) >= observed - 1e-12:
                extreme += 1
        return round(extreme / total, 4)

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_resamples):
        s = sum(d if rng.getrandbits(1) else -d for d in diffs)
        if abs(s / n) >= observed - 1e-12:
            extreme += 1
    return round((extreme + 1) / (n_resamples + 1), 4)


def wilcoxon_signed_rank_pvalue(scores_a: list[float], scores_b: list[float]) -> float | None:
    """Two-sided Wilcoxon signed-rank test p-value (uses scipy if available, else normal approx)."""
    if len(scores_a) != len(scores_b) or not scores_a:
        return None
    diffs = [b - a for a, b in zip(scores_a, scores_b) if not math.isclose(b - a, 0.0, abs_tol=1e-12)]
    if not diffs:
        return 1.0

    try:
        from scipy.stats import wilcoxon  # type: ignore[import-not-found]

        _, p_val = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
        return round(float(p_val), 4)
    except Exception:
        pass

    n = len(diffs)
    if n < 5:
        return paired_permutation_pvalue(scores_a, scores_b)

    abs_indexed = sorted(enumerate(abs(d) for d in diffs), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and math.isclose(abs_indexed[j + 1][1], abs_indexed[i][1], abs_tol=1e-12):
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[abs_indexed[k][0]] = avg_r
        i = j + 1

    w_pos = sum(r for d, r in zip(diffs, ranks) if d > 0)
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    if var_w <= 0:
        return 1.0
    z = (abs(w_pos - mean_w) - 0.5) / math.sqrt(var_w)
    p_val = math.erfc(max(0.0, z) / math.sqrt(2.0))
    return round(min(1.0, max(0.0, p_val)), 4)


def compare_two_pipelines(
    pipeline_a: str,
    records_a: list[EvalRecord],
    pipeline_b: str,
    records_b: list[EvalRecord],
    *,
    metrics: list[str] | None = None,
    seed: int = 42,
) -> list[PairwiseMetricComparison]:
    """Compare two pipelines across all shared case_ids for each numeric metric."""
    by_case_a = {r.case_id: r for r in records_a}
    by_case_b = {r.case_id: r for r in records_b}
    shared_ids = sorted(set(by_case_a) & set(by_case_b))
    if not shared_ids:
        return []

    if metrics is None:
        metric_set: set[str] = set()
        for cid in shared_ids:
            metric_set.update(by_case_a[cid].metrics.keys())
            metric_set.update(by_case_b[cid].metrics.keys())
        metrics = sorted(metric_set)

    results: list[PairwiseMetricComparison] = []
    for metric in metrics:
        paired_a: list[float] = []
        paired_b: list[float] = []
        for cid in shared_ids:
            va = by_case_a[cid].metrics.get(metric)
            vb = by_case_b[cid].metrics.get(metric)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                paired_a.append(float(va))
                paired_b.append(float(vb))
        if not paired_a:
            continue
        mean_diff, ci_lo, ci_hi = paired_bootstrap_ci(paired_a, paired_b, seed=seed)
        perm_p = paired_permutation_pvalue(paired_a, paired_b, seed=seed)
        wilc_p = wilcoxon_signed_rank_pvalue(paired_a, paired_b)
        results.append(
            PairwiseMetricComparison(
                metric=metric,
                pipeline_a=pipeline_a,
                pipeline_b=pipeline_b,
                n_paired=len(paired_a),
                mean_a=round(sum(paired_a) / len(paired_a), 4),
                mean_b=round(sum(paired_b) / len(paired_b), 4),
                mean_diff_b_minus_a=mean_diff,
                ci95_low=ci_lo,
                ci95_high=ci_hi,
                permutation_p_value=perm_p,
                wilcoxon_p_value=wilc_p,
                significant_at_05=(perm_p < 0.05),
            )
        )
    return results


@dataclass
class PPICalibratedEstimate:
    """ARES / Prediction-Powered Inference (PPI) debiased score & valid confidence interval.

    Implements Angelopoulos et al. (Science 2023) / Saad-Falcon et al. (ARES, NAACL 2024):
    theta_ppi = mean(Y_hat_unlabeled) + mean(Y_human_calib - Y_hat_calib)
    """

    raw_judge_mean: float
    bias_rectifier: float
    ppi_estimate: float
    ci95_low: float
    ci95_high: float
    n_calibration: int
    n_unlabeled: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sample_variance(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return sum((x - m) ** 2 for x in vals) / (len(vals) - 1)


def ppi_calibrated_ci(
    unlabeled_judge_scores: list[float],
    calib_human_scores: list[float],
    calib_judge_scores: list[float],
    *,
    z_critical: float = 1.959964,
) -> PPICalibratedEstimate:
    """Compute ARES Prediction-Powered Inference (PPI) rectified mean and 95% CI.

    Uses a small human-annotated calibration set `(calib_human_scores, calib_judge_scores)` to
    mathematically debias automated LLM-judge scores over a larger `unlabeled_judge_scores` set.
    """
    if not unlabeled_judge_scores:
        raise ValueError("unlabeled_judge_scores must be non-empty")
    if len(calib_human_scores) != len(calib_judge_scores) or not calib_human_scores:
        raise ValueError("calib_human_scores and calib_judge_scores must be non-empty and equal length")

    n_unlab = len(unlabeled_judge_scores)
    n_calib = len(calib_human_scores)

    raw_mean = sum(unlabeled_judge_scores) / n_unlab
    residuals = [yh - yj for yh, yj in zip(calib_human_scores, calib_judge_scores)]
    rectifier = sum(residuals) / n_calib
    theta_ppi = raw_mean + rectifier

    se_ppi = math.sqrt(
        (_sample_variance(unlabeled_judge_scores) / n_unlab)
        + (_sample_variance(residuals) / n_calib)
    )
    ci_lo = theta_ppi - z_critical * se_ppi
    ci_hi = theta_ppi + z_critical * se_ppi

    return PPICalibratedEstimate(
        raw_judge_mean=round(raw_mean, 4),
        bias_rectifier=round(rectifier, 4),
        ppi_estimate=round(theta_ppi, 4),
        ci95_low=round(ci_lo, 4),
        ci95_high=round(ci_hi, 4),
        n_calibration=n_calib,
        n_unlabeled=n_unlab,
    )
