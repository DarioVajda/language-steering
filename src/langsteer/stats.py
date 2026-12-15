"""Paired significance tests (the exact McNemar test, the Holm correction), bootstrap intervals and Cohen's kappa."""
import math


def mcnemar(a, b):
    """Exact two-sided McNemar p for paired booleans; returns (b_only, a_only, p)."""
    n01, n10 = sum((not x) and y for x, y in zip(a, b)), sum(x and not y for x, y in zip(a, b))
    n, k = n01 + n10, min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return n01, n10, p


def holm(ps):
    """Holm-adjusted p-values (step-down, family-wise error rate), in the order of ps."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [1.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


# ---------------------------------------------------------------- bootstrap over items
# 2000 resamples of the test items, the same items for every pair and arm in a resample, so that differences between
# arms get intervals too: boot = np.random.default_rng(SEED).integers(0, n, (N_BOOT, n))
N_BOOT, SEED = 2000, 0


def ci(diff, boot):
    """Point estimate and 95% percentile interval of the mean over items, given resampled item indices."""
    import numpy as np
    return [float(diff.mean()), *map(float, np.percentile(diff[boot].mean(-1), [2.5, 97.5]))]


def fmt(c, sign=""):
    return f"{c[0]:{sign}.3f} [{c[1]:{sign}.3f}, {c[2]:{sign}.3f}]"


def kappa(a, b):
    """Cohen's kappa over the last axis of two boolean arrays (error consistency: agreement on per-item correctness
    beyond the agreement expected from the two accuracies alone)."""
    pa, pb = a.mean(-1), b.mean(-1)
    obs = (a == b).mean(-1)
    exp = pa * pb + (1 - pa) * (1 - pb)
    assert (exp < 1).all(), "kappa undefined: an arm is right on every item or wrong on every item"
    return (obs - exp) / (1 - exp)
