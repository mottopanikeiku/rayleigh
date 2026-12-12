"""Paired binary statistics and two-sided Gaussian sample-size approximations."""

import math
from fractions import Fraction
from numbers import Integral, Real

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri
from scipy.stats import beta, binom


def _binary_pair(a, b, minimum=1):
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError("a and b must be aligned one-dimensional binary arrays")
    if a.size < minimum:
        raise ValueError(f"a and b must contain at least {minimum} items")
    for values in (a, b):
        if values.dtype.kind not in "buif" or not np.all((values == 0) | (values == 1)):
            raise ValueError("a and b must contain only binary values 0 and 1")
    # Convert before subtracting: uint8 subtraction would otherwise wrap around.
    return a.astype(np.float64, copy=False), b.astype(np.float64, copy=False)


def _independent(n, sa, sb):
    return Fraction(sa * (n - sa) + sb * (n - sb), n * n)


def _paired(n, sa, sb, discordant):
    # Sum of squared differences = discordances; sum of differences = sa-sb.
    return Fraction(n * discordant - (sa - sb) ** 2, n * (n - 1))


def _paired_counts(a, b):
    """Sufficient counts for comparing both variances to exact target limits."""
    a, b = _binary_pair(a, b, minimum=2)
    sa, sb = int(np.count_nonzero(a)), int(np.count_nonzero(b))
    return len(a), sa, sb, int(np.count_nonzero(a != b))


def paired_variance(a, b) -> float:
    """Sample variance (ddof=1) of aligned binary differences A minus B."""
    return float(_paired(*_paired_counts(a, b)))


def unpaired_variance(a, b) -> float:
    """Plug-in binomial variance pA(1-pA)+pB(1-pB), without dividing by n."""
    a, b = _binary_pair(a, b)
    return float(_independent(len(a), int(np.count_nonzero(a)), int(np.count_nonzero(b))))


def paired_se(a, b) -> float:
    """IID-item standard error of the paired mean difference."""
    variance = paired_variance(a, b)
    return math.sqrt(variance / len(a))


def unpaired_se(a, b) -> float:
    """Standard error assuming independent model outcomes and IID items."""
    variance = unpaired_variance(a, b)
    return math.sqrt(variance / len(a))


def correlation(a, b) -> float | None:
    """Empirical Pearson correlation, or None when either marginal is constant."""
    a, b = _binary_pair(a, b)
    a, b = a - a.mean(), b - b.mean()
    denominator = math.sqrt(float(a @ a) * float(b @ b))
    if denominator == 0:
        return None
    return float(np.clip((a @ b) / denominator, -1, 1))


def clustered_se(a, b, groups) -> float:
    """CR1 intercept SE for the item-weighted difference, with >=2 clusters.

    This estimates uncertainty for the supplied cluster design, not an IID
    item-count planning variance. More items need not mean more clusters.
    """
    a, b = _binary_pair(a, b, minimum=2)
    groups = np.asarray(groups)
    if groups.ndim != 1 or groups.shape != a.shape:
        raise ValueError("groups must be one-dimensional and aligned with a and b")
    if groups.dtype.kind in "fc" and not np.all(np.isfinite(groups)):
        raise ValueError("group labels must be finite")
    try:
        labels, inverse = np.unique(groups, return_inverse=True)
    except TypeError as exc:
        raise ValueError("group labels must be comparable") from exc
    count = len(labels)
    if count < 2:
        raise ValueError("clustered_se requires at least two distinct groups")
    differences = a - b
    sums = np.bincount(inverse, weights=differences - differences.mean())
    variance = count / (count - 1) * float(sums @ sums) / a.size**2
    return math.sqrt(variance)


def _finite_real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _variance_alpha(variance, alpha):
    variance = _finite_real(variance, "variance")
    if variance <= 0:
        raise ValueError(
            "variance must be strictly positive; a zero-variance pilot cannot support "
            "sample-size planning"
        )
    alpha = _finite_real(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    return variance, alpha


def _item_count(n):
    if isinstance(n, bool) or not isinstance(n, Integral) or n <= 0:
        raise ValueError("n must be a positive integer")
    return int(n)


def _normal_power(noncentrality, z):
    return float(ndtr(-z - noncentrality) + ndtr(noncentrality - z))


def gaussian_power(delta, variance, n, alpha=0.05) -> float:
    """Two-tailed normal-approximation power, not exact binary-test power."""
    delta = _finite_real(delta, "delta")
    if abs(delta) > 1:
        raise ValueError("delta must have absolute value at most 1")
    variance, alpha = _variance_alpha(variance, alpha)
    n = _item_count(n)
    noncentrality = abs(delta) * math.sqrt(n) / math.sqrt(variance)
    return _normal_power(noncentrality, -ndtri(alpha / 2))


def _target_noncentrality(alpha, power):
    power = _finite_real(power, "power")
    if not alpha < power < 1:
        raise ValueError("power must be greater than alpha and strictly less than 1")
    z = -ndtri(alpha / 2)
    upper = max(1.0, float(z + ndtri(power)))
    while _normal_power(upper, z) < power:
        upper *= 2
    return float(brentq(lambda value: _normal_power(value, z) - power, 0, upper, xtol=5e-15))


def required_items(delta, variance, alpha=0.05, power=0.8) -> int:
    """Minimal integer IID items per model for a fixed target effect and variance."""
    delta = _finite_real(delta, "delta")
    if not 0 < abs(delta) <= 1:
        raise ValueError("target delta must have absolute value in (0, 1]")
    variance, alpha = _variance_alpha(variance, alpha)
    noncentrality = _target_noncentrality(alpha, power)
    try:
        upper = max(1, math.ceil((noncentrality * math.sqrt(variance) / abs(delta)) ** 2))
    except (OverflowError, ValueError) as exc:
        raise ValueError("required item count exceeds floating-point planning range") from exc
    # Correct root/rounding error with monotone integer search, including n=1.
    while gaussian_power(delta, variance, upper, alpha) < power:
        upper *= 2
    lower = 0
    while upper - lower > 1:
        middle = (upper + lower) // 2
        if gaussian_power(delta, variance, middle, alpha) >= power:
            upper = middle
        else:
            lower = middle
    return upper


def minimum_detectable_difference(variance, n, alpha=0.05, power=0.8) -> float:
    """Fixed-variance Gaussian MDE; values above 1 indicate an impossible binary gap."""
    variance, alpha = _variance_alpha(variance, alpha)
    n = _item_count(n)
    noncentrality = _target_noncentrality(alpha, power)
    return noncentrality * math.sqrt(variance) / math.sqrt(n)


def mcnemar_pvalue(a, b) -> float:
    """Exact two-sided conditional McNemar p-value for aligned binary items."""
    a, b = _binary_pair(a, b)
    b_only = int(np.count_nonzero((a == 0) & (b == 1)))
    a_only = int(np.count_nonzero((a == 1) & (b == 0)))
    discordance = a_only + b_only
    if discordance == 0:
        return 1.0
    return min(1.0, float(2 * binom.cdf(min(a_only, b_only), discordance, 0.5)))


def _mcnemar_tails(m, theta, alpha):
    """Conditional rejection probabilities of the exact two-sided McNemar test.

    Given m discordant items whose A-only count is Binomial(m, theta), return the
    probabilities of rejecting with a low and a high A-only count, respectively.
    """
    # Largest k with 2 * P[Bin(m, 1/2) <= k] <= alpha. The quantile
    # itself generally lies just outside that rejection region.
    cutoff = binom.ppf(alpha / 2, m, 0.5).astype(np.int64)
    cutoff -= 2 * binom.cdf(cutoff, m, 0.5) > alpha
    return binom.cdf(cutoff, m, theta), binom.sf(m - cutoff - 1, m, theta)


def exact_mcnemar_power(delta, discordance, n, alpha=0.05) -> float:
    """Reference power of the exact two-sided McNemar test on IID binary pairs.

    Let M ~ Binomial(n, discordance). Conditional on M=m, the A-only count is
    Binomial(m, (discordance + delta) / (2 * discordance)). Sum the probability
    of rejection over every m, including zero. No normal approximation or
    Monte Carlo is used. Runtime is linear in n; working memory is bounded.
    This is known-DGP power, not a guarantee from plug-in pilot parameters.
    """
    delta = _finite_real(delta, "delta")
    discordance = _finite_real(discordance, "discordance")
    alpha = _finite_real(alpha, "alpha")
    n = _item_count(n)
    if not abs(delta) <= discordance <= 1:
        raise ValueError("require abs(delta) <= discordance <= 1")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    if discordance == 0:
        return 0.0
    theta = (1 + delta / discordance) / 2
    pieces = []
    for start in range(0, n + 1, 65536):
        m = np.arange(start, min(n + 1, start + 65536))
        low, high = _mcnemar_tails(m, theta, alpha)
        pieces.append(float(binom.pmf(m, n, discordance) @ (low + high)))
    return float(np.clip(math.fsum(pieces), 0, 1))


def _pilot_counts(values):
    """Use signed arithmetic and keep unit increments exact in float64."""
    values = np.asarray(values)
    if values.dtype.kind not in "iu" or np.any(values < 0) or np.any(values >= 2**53):
        raise ValueError("pilot counts must be nonnegative integers below 2**53")
    return values.astype(np.int64, copy=False)


def discordance_upper_bound(discordant, n, confidence=0.95):
    """One-sided Clopper-Pearson upper bound on q = P(A != B) from a paired pilot.

    Var(A - B) = q - delta**2 <= q, so the bound is a conservative planning
    variance that ignores the pilot's signed gap. A pilot without discordant
    items still gives a positive bound; an all-discordant pilot gives 1.
    Accepts integer scalars or broadcastable integer arrays with n < 2**53.
    """
    discordant, n = _pilot_counts(discordant), _pilot_counts(n)
    if np.any(n < 1) or np.any(discordant > n):
        raise ValueError("require n >= 1 and 0 <= discordant <= n")
    confidence = _finite_real(confidence, "confidence")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")
    interior = beta.ppf(confidence, discordant + 1, np.maximum(n - discordant, 1))
    bound = np.where(discordant < n, interior, 1.0)
    return float(bound) if bound.ndim == 0 else bound


def holm_adjust(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values in original order; no independence needed."""
    values = np.asarray(pvalues, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("pvalues must be a one-dimensional array of finite values")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("pvalues must lie in [0, 1]")
    order = np.argsort(values, kind="stable")
    adjusted = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(values.size, 0, -1)))
    result = np.empty_like(values)
    result[order] = adjusted
    return result
