"""Independent finite-enumeration checks. Run from this directory or as a script."""

import math
import unittest
from functools import cache
from itertools import product

import numpy as np
from audit import Audit, Sample, replay


def direct(s):
    m, n, x = s.size, s.seen, s.flips
    for k in range(x, x + s.left + 1):
        yield k, math.comb(m, n) / ((n + 1) * math.comb(k, x) * math.comb(m - k, n - x))


class AuditTest(unittest.TestCase):
    def test_opposite_decision_search_matches_full_grid(self):
        for m, n in [(0, 0), (8, 0), (0, 9), (8, 10), (73, 42)]:
            audit = Audit(m, n)
            samples = [
                [Sample(k), Sample(k, k), Sample(k, k, k), Sample(k, k // 2, k // 3)]
                for k in (m, n)
            ]
            for a, b in product(*samples):
                ref = [math.inf, math.inf]
                for i, el in direct(a):
                    for j, eg in direct(b):
                        bad = int(i > (15 * m) // 100 or i - j > (m + n) // 100)
                        ref[bad] = min(ref[bad], math.log(el * (1 + eg) / 2))
                np.testing.assert_allclose(audit.minima(a, b), ref, atol=1e-11, rtol=0)

    def test_veto_is_not_offset_by_more_gains(self):
        for mode in ("proportional", "losses-first", "projected"):
            self.assertEqual(
                replay(np.array([1, 1, 0, 0, 0, 0, 0, 0]), np.ones(8), mode), (False, 8, 8)
            )
            self.assertEqual(replay(np.zeros(0), np.ones(3), mode), (True, 0, 0))
        audit = Audit(80, 20)
        self.assertTrue(audit.passes(12, 11))
        self.assertFalse(audit.passes(13, 20))
        self.assertFalse(audit.passes(12, 10))

    def test_early_acceptance_can_miss_two_unseen_losses(self):
        # Loss cap 15, net slack 1, no possible gains. The least surprising
        # failing total is 2. At 97 draws E(2)=4950/(98*3); at 98 it is 50.
        audit = Audit(100, 0)
        self.assertIsNone(audit.verdict(Sample(100, 97), Sample(0)))
        self.assertIs(audit.verdict(Sample(100, 98), Sample(0)), True)
        self.assertIs(audit.verdict(Sample(100, 100, 2), Sample(0)), False)

    def test_early_rejection_while_passing_is_still_possible(self):
        # Unseen gains can offset the entire veto allowance. For an all-loss
        # prefix the largest passing total maximizes its probability.
        size = 100_000
        cap = 15_000
        audit = Audit(size, size)
        for n in (2, 3):
            ratio = math.comb(size, n) / ((n + 1) * math.comb(cap, n))
            losses, gains = Sample(size, n, n), Sample(size)
            self.assertAlmostEqual(audit.minima(losses, gains)[0], math.log(ratio), places=8)
            self.assertIs(audit.verdict(losses, gains), None if n == 2 else False)
        self.assertTrue(audit.passes(cap, cap))

    def test_every_eight_by_eight_order(self):
        # Count completions when a path stops. This partitions all 2^16 possible
        # pairs of binary sequences by fixed stratum totals without using simulation.
        audit = Audit(8, 8)

        @cache
        def decide(a, b):
            return audit.verdict(a, b)

        for mode in ("proportional", "losses-first", "projected"):
            totals = np.zeros((9, 9), dtype=int)
            wrong = np.zeros_like(totals)
            states = {(Sample(8, 1, x), Sample(8, 1, y)): 1 for x, y in product(range(2), repeat=2)}
            while states:
                future = {}
                for (a, b), weight in states.items():
                    answer = decide(a, b)
                    if answer is not None:
                        for i in range(a.left + 1):
                            for j in range(b.left + 1):
                                lost, gained = a.flips + i, b.flips + j
                                count = weight * math.comb(a.left, i) * math.comb(b.left, j)
                                totals[lost, gained] += count
                                if answer != (lost <= 1 and lost <= gained):
                                    wrong[lost, gained] += count
                    else:
                        u, v = audit.allocate(a, b, mode, batch=1)
                        self.assertEqual(u + v, 1)
                        for x in range(2):
                            next_state = a.extend(u, x * u), b.extend(v, x * v)
                            future[next_state] = future.get(next_state, 0) + weight
                states = future
            counts = [math.comb(8, i) for i in range(9)]
            np.testing.assert_array_equal(totals, np.outer(counts, counts))
            self.assertTrue(np.all(wrong * 20 <= totals), mode)


if __name__ == "__main__":
    unittest.main()
