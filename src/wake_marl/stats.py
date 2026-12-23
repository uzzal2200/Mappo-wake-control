"""Seed-paired t-tests with Holm-Bonferroni correction (paper Section 7.3)."""
from __future__ import annotations
import numpy as np
from scipy import stats


def paired_p(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(stats.ttest_rel(a, b).pvalue) if len(a) > 1 and len(a) == len(b) else float("nan")


def holm_bonferroni(pvals: dict) -> dict:
    """Step-down Holm adjustment. `pvals`: {name: p}. Returns {name: p_adj}."""
    items = sorted(((k, v) for k, v in pvals.items() if not np.isnan(v)), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return {**{k: float("nan") for k in pvals}, **out}


def significance_vs(per_seed: dict, ref="ippo", alpha=0.05) -> dict:
    """per_seed: {method: [AEP per seed]} -> {method: (p_raw, p_adj, significant)} against `ref`."""
    raw = {m: paired_p(v, per_seed[ref]) for m, v in per_seed.items() if m != ref and len(v) == len(per_seed[ref])}
    adj = holm_bonferroni(raw)
    return {m: (raw[m], adj[m], bool(adj[m] < alpha)) for m in raw}
