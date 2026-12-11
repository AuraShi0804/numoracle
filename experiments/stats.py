"""Small statistics helpers for the mutation reports: Wilson score intervals and the exact McNemar test."""
import math

Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    """Wilson score interval for k successes out of n (95% by default). Returns (lo, hi); (nan, nan) for n == 0."""
    if n <= 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def pct(x, digits=1):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{digits}f}%"


def fmt_rate(k, n, digits=1):
    """'k/n (p%, 95% CI lo-hi%)'."""
    if n <= 0:
        return "n/a"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({pct(k / n, digits)}, {100 * lo:.{digits}f}-{100 * hi:.{digits}f}%)"


def mcnemar_exact(b, c):
    """Two-sided exact McNemar test on the discordant counts b (only the first method succeeds) and c (only the second):
    binomial(b + c, 1/2). Returns the p-value (1.0 when there are no discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def fmt_p(p):
    if p is None:
        return "n/a"
    return f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}"
