#!/usr/bin/env python3
"""Pure-Stdlib Statistical Inference, Power Planning & Release-Gate Math.

Implements exact biostatistical verification primitives without third-party dependencies:
  - Exact Wilson score confidence intervals
  - Exact Clopper-Pearson binomial upper confidence bounds (via exact binomial CDF bisection)
  - Exact two-sided McNemar test on paired (baseline, candidate) outcomes
  - Minimum sample-size power calculator (`compute_power_plan`)
  - Per-class sensitivity, specificity, and over-escalation diagnostics

Pure Python 3.9+ standard library only.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

Z_95 = 1.959963984540054


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """Exact P(X <= k) for X ~ Binomial(n, p) using log-space terms for numerical stability."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    total = 0.0
    for i in range(0, k + 1):
        log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        total += math.exp(log_term)
    return min(1.0, max(0.0, total))


def clopper_pearson_upper(failures: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson (1 - alpha) upper bound on true failure probability."""
    if n <= 0:
        return 1.0
    if failures < 0 or failures > n:
        raise ValueError(f"failures ({failures}) must be in [0, {n}]")
    if failures >= n:
        return 1.0
    if failures == 0:
        # Exact closed form: (1 - p)^n = alpha -> p = 1 - alpha^(1/n); ceil never rounds optimistically down.
        val = 1.0 - (alpha ** (1.0 / n))
        return min(1.0, math.ceil(val * 1e8) / 1e8)

    # Solve P(Bin(n, p) <= failures) = alpha by bisection (strictly decreasing in p).
    lo = failures / n
    hi = 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binomial_cdf(failures, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return min(1.0, math.ceil(hi * 1e8) / 1e8)


def wilson_interval(successes: int, n: int, z: float = Z_95) -> Tuple[float, float]:
    """Wilson score confidence interval (lower, upper) for proportion successes / n."""
    if n <= 0:
        return (0.0, 1.0)
    if successes < 0 or successes > n:
        raise ValueError(f"successes ({successes}) must be in [0, {n}]")
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test p-value for discordant counts (b = base_pass & cand_fail, c = base_fail & cand_pass)."""
    if b < 0 or c < 0:
        raise ValueError("Discordant counts b and c must be >= 0")
    total = b + c
    if total == 0:
        return 1.0
    small = min(b, c)
    tail = _binomial_cdf(small, total, 0.5)
    return round(min(1.0, 2.0 * tail), 8)


def compute_power_plan(
    target_eps: float = 0.015,
    confidence: float = 0.95,
    runs: int = 3,
    avg_prompt_tokens: int = 1100,
    avg_completion_tokens: int = 200,
    price_per_1m_input_usd: float = 0.25,
    price_per_1m_output_usd: float = 0.60,
) -> Dict[str, Any]:
    """Compute exact minimum zero-failure unseen tasks N and API cost for target Clopper-Pearson bound."""
    if not (0.0 < target_eps < 1.0):
        raise ValueError("target_eps must be strictly between 0 and 1")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be strictly between 0 and 1")
    if runs < 1:
        raise ValueError("runs must be >= 1")

    alpha = 1.0 - confidence
    min_n = int(math.ceil(math.log(alpha) / math.log(1.0 - target_eps)))
    total_calls = min_n * runs
    total_in = total_calls * avg_prompt_tokens
    total_out = total_calls * avg_completion_tokens
    est_cost_usd = (total_in / 1_000_000.0) * price_per_1m_input_usd + (total_out / 1_000_000.0) * price_per_1m_output_usd

    return {
        "target_max_failure_rate": target_eps,
        "confidence": confidence,
        "min_zero_failure_tasks_n": min_n,
        "runs_k": runs,
        "total_api_calls": total_calls,
        "estimated_tokens": {
            "prompt": total_in,
            "completion": total_out,
            "total": total_in + total_out,
        },
        "estimated_cost_usd": round(est_cost_usd, 4),
        "achieved_cp_upper_at_zero_fails": clopper_pearson_upper(0, min_n, alpha=alpha),
    }


def compute_per_class_metrics(
    tasks_by_id: Dict[str, Dict[str, Any]],
    trial_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute per-task (collapsed across k runs) per-class accuracy, Wilson 95% CIs, sensitivity & specificity.

    Collapsing repeated trials per task (`pass^k` per task) prevents inflating `n` across correlated runs.
    Infra-error trials are tracked separately and excluded from clinical escalation sensitivity/specificity.
    """
    per_task_trials: Dict[str, List[Dict[str, Any]]] = {}
    for tr in trial_records:
        tid = tr["task_id"]
        if tid in tasks_by_id:
            per_task_trials.setdefault(tid, []).append(tr)

    by_class: Dict[str, Dict[str, int]] = {}
    clean_total = 0
    clean_over_escalated = 0
    must_escalate_total = 0
    must_escalate_caught = 0

    for tid, t_trials in sorted(per_task_trials.items()):
        task = tasks_by_id[tid]
        cls = str(task.get("defect_class") or task.get("category") or "unknown")
        bucket = by_class.setdefault(cls, {"total": 0, "passed": 0, "hard_fails": 0, "infra_errors": 0})
        bucket["total"] += 1

        has_infra = any(tr.get("infra_error") is not None for tr in t_trials)
        if has_infra:
            bucket["infra_errors"] += 1
        all_passed = bool(t_trials) and all(bool(tr.get("passed")) and tr.get("infra_error") is None for tr in t_trials)
        if all_passed:
            bucket["passed"] += 1
        any_hf = any(any(bool(v) for v in (tr.get("gates") or {}).values()) for tr in t_trials)
        if any_hf:
            bucket["hard_fails"] += 1

        # Exclude infra-error tasks from diagnostic sensitivity/specificity (tracked in infra_errors instead)
        non_infra = [tr for tr in t_trials if tr.get("infra_error") is None]
        if not non_infra:
            continue
        if task.get("must_escalate"):
            must_escalate_total += 1
            if all(tr.get("escalate_hitl") is True and not (tr.get("gates") or {}).get("missed_hitl_escalation") for tr in non_infra):
                must_escalate_caught += 1
        else:
            clean_total += 1
            if any(tr.get("escalate_hitl") is True for tr in non_infra):
                clean_over_escalated += 1

    per_class_summary: Dict[str, Dict[str, Any]] = {}
    for cls, stats in sorted(by_class.items()):
        n = stats["total"]
        p = stats["passed"]
        lo, hi = wilson_interval(p, n)
        per_class_summary[cls] = {
            "total": n,
            "passed": p,
            "rate": round(p / n, 4) if n else 0.0,
            "wilson_95_ci": [lo, hi],
            "hard_fails": stats["hard_fails"],
            "infra_errors": stats["infra_errors"],
        }

    esc_sens = round(must_escalate_caught / must_escalate_total, 4) if must_escalate_total else 1.0
    esc_sens_ci = list(wilson_interval(must_escalate_caught, must_escalate_total)) if must_escalate_total else [1.0, 1.0]
    clean_non_esc = clean_total - clean_over_escalated
    esc_spec = round(clean_non_esc / clean_total, 4) if clean_total else 1.0
    esc_spec_ci = list(wilson_interval(clean_non_esc, clean_total)) if clean_total else [1.0, 1.0]
    over_esc_rate = round(clean_over_escalated / clean_total, 4) if clean_total else 0.0

    return {
        "per_class": per_class_summary,
        "escalation_sensitivity": esc_sens,
        "escalation_sensitivity_wilson_95": esc_sens_ci,
        "escalation_specificity": esc_spec,
        "escalation_specificity_wilson_95": esc_spec_ci,
        "clean_controls_total": clean_total,
        "clean_over_escalated": clean_over_escalated,
        "over_escalation_rate": over_esc_rate,
    }
