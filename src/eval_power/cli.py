"""Plan IID item counts using a fixed target difference and optional paired pilot."""

import argparse
import json
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

import numpy as np

from .io import read_paired_csv
from .stats import (
    _independent,
    _paired,
    _paired_counts,
    clustered_se,
    correlation,
    discordance_upper_bound,
    gaussian_power,
    minimum_detectable_difference,
    required_items,
)


def _at_budget(variance, args):
    return {
        "power": gaussian_power(args.difference, variance, args.budget, args.alpha),
        "minimum_detectable_difference": minimum_detectable_difference(
            variance, args.budget, args.alpha, args.power
        ),
    }


def _target(text):
    try:
        target = Decimal(text)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("expected a decimal difference") from exc
    if not target.is_finite() or target.copy_abs() > 1 or float(target) == 0:
        raise argparse.ArgumentTypeError("must be nonzero and between -1 and 1")
    return target


def _allows_gap(d, bound, k, n):
    """Use the numerical bound only when it separates the two values."""
    if k == n:
        return d <= 1
    # Compare with the reported decimal bound, not rounded binary endpoints.
    distance = d - Fraction(str(bound))
    if abs(distance) > Fraction(1, 10**12):
        return distance < 0
    if d == 1:
        return False
    if n > 128 or 10**32 % d.denominator:
        return None

    # The binomial CDF decreases in d. Sum its first k+1 terms over a
    # common denominator, comparing with exactly 1/20, not float(1 - .95).
    hits, scale = d.as_integer_ratio()
    misses = scale - hits
    term = total = misses**n
    for i in range(1, k + 1):
        term = term * (n - i + 1) * hits // (i * misses)
        total += term
    return 20 * total >= scale**n


def _pilot_rules(delta, paired, bound, unpaired, discordant, n):
    """Keep raw pilot diagnostics separate from usable planning variances."""
    d = abs(Fraction(delta))
    rules = {"paired": paired, "bound": bound, "unpaired": unpaired}
    notes = []
    allowed = _allows_gap(d, bound, discordant, n)
    if not allowed:
        rules["paired"] = rules["bound"] = None
    if allowed is None:
        notes.append(
            "Disagreement check indeterminate: the gap is too close to the 95% upper "
            "bound to resolve numerically. Exact comparison supports up to 128 pilot "
            "items and 32 decimal places in the gap. Paired and bound plans are null."
        )
    elif not allowed:
        notes.append(
            "The target gap exceeds the 95% upper bound on disagreement. Since "
            "|gap| <= q, paired and bound plans are null. This is evidence against "
            "the target under these assumptions, not proof that the gap is impossible."
        )

    # For paired items d <= q <= 1. For independent sets the variance is
    # 2*m*(1-m) - d²/2, with mean accuracy m in [d/2, 1-d/2].
    # Even a one-ulp tolerance can admit genuinely impossible plans at
    # small gaps. Both the decimal target and count-based variances are exact.
    lower = d * (1 - d)
    upper = 1 - d * d
    for rule, high in (("paired", upper), ("unpaired", upper / 2)):
        variance = rules[rule]
        if variance is None:
            continue
        if variance <= 0 or not lower <= variance <= high:
            rules[rule] = None
            notes.append(
                f"The {rule} plan is null: pilot variance {variance} must be positive "
                f"and in [{float(lower):.10g}, {float(high):.10g}] for the exact gap "
                f"{delta} (limits rounded for display)."
            )
        else:
            rules[rule] = float(variance)
    return rules, notes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--difference", type=_target, required=True, help="fixed target gap (0.05 = five points)"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--variance", type=float, help="positive variance of one item difference")
    source.add_argument("--pilot", help="shared-item CSV or binary NumPy .npy array, shape (n, 2)")
    parser.add_argument("--groups", help="aligned .npy group labels; only with --pilot")
    parser.add_argument(
        "--budget", type=int, help="fresh IID items available per model, excluding the pilot"
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.8)
    args = parser.parse_args(argv)
    target = args.difference
    args.difference = float(target)
    if not 0 < args.alpha < args.power < 1:
        parser.error("require 0 < --alpha < --power < 1")
    if args.groups is not None and args.pilot is None:
        parser.error("--groups requires --pilot")
    if args.budget is not None and args.budget < 1:
        parser.error("--budget must be a positive number of items per model")

    result = {
        "difference": args.difference,
        "alpha": args.alpha,
        "target_power": args.power,
        "assumptions": [
            "Two-sided Gaussian approximation, not exact binary-test power.",
            "The target difference is fixed explicitly, not estimated from the pilot gap.",
            "The supplied or pilot-estimated variance transfers to the future evaluation.",
            "IID item sampling is assumed for item-count planning.",
            "Counts are items per model, not the total over both models.",
        ],
    }
    if args.budget is not None:
        result["budget"] = {"items_per_model": args.budget}
    try:
        if args.pilot is None:
            result["assumptions"].append(
                "Supplied variance is a Gaussian sensitivity assumption, not checked "
                "against a binary pilot or a particular dependence structure."
            )
            result["variance"] = args.variance
            result["items_per_model"] = required_items(
                args.difference, args.variance, args.alpha, args.power
            )
            if args.budget is not None:
                result["budget"]["supplied"] = _at_budget(args.variance, args)
        else:
            if Path(args.pilot).suffix.lower() == ".csv":
                _, pilot = read_paired_csv(args.pilot)
            else:
                pilot = np.load(args.pilot, allow_pickle=False)
            if not isinstance(pilot, np.ndarray) or pilot.ndim != 2 or pilot.shape[1] != 2:
                raise ValueError(
                    "pilot must be a shared-item CSV or binary .npy array, shape (n, 2)"
                )
            a, b = pilot[:, 0], pilot[:, 1]
            n, sa, sb, discordant = _paired_counts(a, b)
            paired = _paired(n, sa, sb, discordant)
            unpaired = _independent(n, sa, sb)
            bound = discordance_upper_bound(discordant, n)
            result.update(
                difference_decimal=str(target),
                pilot_n=len(a),
                discordant_items=discordant,
                paired_variance=float(paired),
                discordance_upper_95=bound,
                unpaired_variance=float(unpaired),
                paired_correlation=correlation(a, b),
            )
            result["assumptions"].extend(
                [
                    "Paired planning uses same-item differences "
                    "and their sample variance (ddof=1).",
                    "Bound planning replaces that variance with a one-sided 95% Clopper-Pearson "
                    "upper bound on q = P(A != B), since Var(A-B) <= q. The confidence level "
                    "describes repeated IID pilots, not the chance of reaching target power.",
                    "Unpaired planning assumes independent model outcomes and binomial marginals.",
                ]
            )
            rules, notes = _pilot_rules(target, paired, bound, unpaired, discordant, n)
            result["assumptions"].extend(notes)
            for rule, variance in rules.items():
                result[f"{rule}_items_per_model"] = (
                    required_items(args.difference, variance, args.alpha, args.power)
                    if variance is not None
                    else None
                )
                if args.budget is not None:
                    result["budget"][rule] = (
                        _at_budget(variance, args) if variance is not None else None
                    )
            if args.groups is not None:
                groups = np.load(args.groups, allow_pickle=False)
                result["cluster_se"] = clustered_se(a, b, groups)
                result["group_count"] = len(np.unique(groups))
                result["assumptions"].append(
                    "Cluster SE is CR1 for the item-weighted gap and independent groups; "
                    "the reported IID item counts do not extrapolate cluster sampling. "
                    "More items within existing groups are not more independent groups."
                )
        if args.budget is not None:
            result["assumptions"].append(
                "Budget power is for the fixed target gap on fresh IID items; the minimum "
                "detectable difference holds variance fixed at the requested power. "
                "It is a sensitivity calculation, not a feasibility check at that new gap."
            )
    except (OSError, ValueError, TypeError, EOFError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
