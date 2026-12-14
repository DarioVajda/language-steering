"""Paired significance tests: the exact McNemar test and the Holm correction."""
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
