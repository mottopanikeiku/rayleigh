"""Replay a risk-limited replacement decision on fixed binary correctness banks."""

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import gammaln

from eval_power.analysis import cell_counts

DATA = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True, slots=True)
class Sample:
    size: int
    seen: int = 0
    flips: int = 0

    @property
    def left(self):
        return self.size - self.seen

    def extend(self, n, x):
        return Sample(self.size, self.seen + n, self.flips + x)

    def forecast(self, n):
        return self.extend(n, round(n * (self.flips + 1) / (self.seen + 2)))


class Audit:
    """The selector sees only two stratum sizes and the revealed sample counts."""

    def __init__(self, successes, misses):
        self.net_slack = (successes + misses) // 100
        self.loss_cap = 15 * successes // 100
        self.logfact = gammaln(np.arange(1, max(successes, misses) + 3, dtype=float))
        # Subtracting log factorials loses precision as the bank grows. Leave a
        # margin in units of the largest operand, not just of the final log ratio.
        self.log_bound = math.log(20) + max(1e-10, 32 * math.ulp(self.logfact[-1]))

    def passes(self, losses, gains):
        return losses <= self.loss_cap and losses <= gains + self.net_slack

    def log_ratios(self, sample):
        """log of uniform-total mixture likelihood divided by fixed-total likelihood."""
        m, n, x = sample.size, sample.seen, sample.flips
        if n == 0:
            return np.zeros(m + 1)
        if n == m:
            return np.array([-math.log1p(m)])
        # Index u denotes remaining flips; the candidate population total is x+u.
        u = np.arange(sample.left + 1)
        f = self.logfact
        return (
            f[m]
            - f[n + 1]
            - f[m - n]
            - f[x + u]
            + f[x]
            + f[u]
            - f[m - x - u]
            + f[n - x]
            + f[m - n - u]
        )

    def minima(self, losses, gains):
        """Minimum log evidence against any passing / any failing finite bank."""
        ell = self.log_ratios(losses)
        g = np.logaddexp(0.0, self.log_ratios(gains)) - math.log(2)
        # For a fixed loss count below the veto, passing is a suffix in gain count.
        # Include empty sets explicitly rather than clipping them to a real candidate.
        prefix = np.concatenate(([np.inf], np.minimum.accumulate(g)))
        suffix = np.concatenate((np.minimum.accumulate(g[::-1])[::-1], [np.inf]))
        totals = losses.flips + np.arange(len(ell))
        cut = np.clip(totals - self.net_slack - gains.flips, 0, len(g))
        cut[totals > self.loss_cap] = len(g)
        return float(np.min(ell + suffix[cut])), float(np.min(ell + prefix[cut]))

    def verdict(self, losses, gains):
        # First check the worst and best possible completions, including census.
        if self.passes(losses.flips + losses.left, gains.flips):
            return True
        if not self.passes(losses.flips, gains.flips + gains.left):
            return False
        yes, no = self.minima(losses, gains)
        if no >= self.log_bound:
            return True
        if yes >= self.log_bound:
            return False
        return None

    def allocate(self, losses, gains, mode, batch=32):
        available = losses.left + gains.left
        n = min(batch, available)
        low, high = max(0, n - gains.left), min(losses.left, n)
        if low == high:
            return low, n - low
        if mode == "proportional":
            a = min(high, max(low, round(n * losses.left / available)))
        elif mode == "losses-first":
            a = high
        elif mode == "projected":
            expect_pass = self.passes(
                losses.forecast(losses.left).flips, gains.forecast(gains.left).flips
            )

            def score(a):
                yes, no = self.minima(losses.forecast(a), gains.forecast(n - a))
                return no if expect_pass else yes

            balanced = min(high, max(low, (n + 1) // 2))
            a = max(dict.fromkeys((balanced, high, low)), key=score)
        else:
            raise ValueError(mode)
        return a, n - a


def replay(loss_stream, gain_stream, mode):
    if not len(loss_stream):
        # Without incumbent successes neither acceptance constraint can fail.
        return True, 0, 0
    losses, gains = Sample(len(loss_stream)), Sample(len(gain_stream))
    audit = Audit(losses.size, gains.size)
    a, b = min(16, losses.size), min(16, gains.size)
    while True:
        losses = losses.extend(a, int(loss_stream[losses.seen : losses.seen + a].sum()))
        gains = gains.extend(b, int(gain_stream[gains.seen : gains.seen + b].sum()))
        decision = audit.verdict(losses, gains)
        if decision is not None:
            return decision, losses.seen, gains.seen
        a, b = audit.allocate(losses, gains, mode)


def replay_bank(task, pairs, shuffles):
    with np.load(DATA / f"{task}.npz", allow_pickle=False) as bank:
        names = bank["models"]
        if pairs * 2 > len(names):
            raise ValueError(f"{task} supports at most {len(names) // 2} disjoint pairs")
        y = bank["correctness"]
    order = np.random.default_rng(2026).permutation(np.argsort(names))[: 2 * pairs]
    for i, (j, k) in enumerate(order.reshape((-1, 2))):
        old, new = y[:, j].astype(bool), y[:, k].astype(bool)
        # Only the scorer sees the complete candidate column. Allocation uses counts.
        _, gained, lost, _ = cell_counts(old, new)
        reference = Audit(int(old.sum()), int((~old).sum())).passes(int(lost), int(gained))
        for draw in range(shuffles):
            rng = np.random.default_rng([2026, i, draw, len(old)])
            losses = ~new[rng.permutation(np.flatnonzero(old))]
            gains = new[rng.permutation(np.flatnonzero(~old))]
            for mode in ("proportional", "losses-first", "projected"):
                answer, a, b = replay(losses, gains, mode)
                yield [
                    task,
                    i,
                    names[j],
                    names[k],
                    draw,
                    mode,
                    len(old),
                    a,
                    b,
                    int(answer),
                    int(reference),
                    a + b if answer == reference else len(old),
                ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--shuffles", type=int, default=2)
    args = parser.parse_args()
    if args.pairs < 1 or args.shuffles < 1:
        parser.error("pairs and shuffles must be positive")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "task",
            "pair",
            "old",
            "new",
            "draw",
            "mode",
            "items",
            "queried_successes",
            "queried_misses",
            "passed",
            "census_pass",
            "charged",
        ]
    )
    for task in ("arc", "gsm8k"):
        try:
            out.writerows(replay_bank(task, args.pairs, args.shuffles))
        except ValueError as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
