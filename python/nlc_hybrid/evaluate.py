#!/usr/bin/env python3
"""YCCA NLC Hybrid-Plus Independent Benchmark Suite & Statistical Tests (Python CLI)."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / max(1, len(xs))


def std_sample(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def confidence_interval_95(xs: Sequence[float]) -> List[float]:
    if not xs:
        return [0.0, 0.0]
    m = mean(xs)
    se = std_sample(xs) / math.sqrt(max(1, len(xs)))
    t_crit = 2.776 if len(xs) == 5 else 1.96
    return [round(m - t_crit * se, 6), round(m + t_crit * se, 6)]


def paired_t_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    n = min(len(a), len(b))
    if n < 2:
        return {"t": 0.0, "p": 1.0, "cohens_d": 0.0}
    diffs = [b[i] - a[i] for i in range(n)]
    md = mean(diffs)
    sd = std_sample(diffs)
    if sd == 0.0:
        return {"t": 0.0, "p": 1.0, "cohens_d": 0.0}
    t_stat = md / (sd / math.sqrt(n))
    # Normal-approx two-sided p-value fallback when scipy is absent
    try:
        from scipy import stats  # type: ignore

        res = stats.ttest_rel(b[:n], a[:n])
        p_val = float(res.pvalue)
    except ImportError:
        z = abs(t_stat)
        p_val = math.erfc(z / math.sqrt(2.0))
    return {"t": round(t_stat, 6), "p": round(p_val, 8), "cohens_d": round(md / sd, 6)}


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        corr = min(1.0, p * (m - rank))
        running_max = max(running_max, corr)
        adjusted[orig_idx] = round(running_max, 8)
    return adjusted


def expected_calibration_error(confidences: Sequence[float], correct: Sequence[int], n_bins: int = 10) -> float:
    if not confidences:
        return 0.0
    ece = 0.0
    n = len(confidences)
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confidences) if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not idxs:
            continue
        acc = sum(correct[i] for i in idxs) / len(idxs)
        avg_conf = sum(confidences[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - avg_conf)
    return round(ece, 6)
