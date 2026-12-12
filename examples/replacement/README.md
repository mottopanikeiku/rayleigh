# When is a replacement good enough?

You know every answer the incumbent got right. You pay for each new candidate answer. What should you check first?

In this historical replay, **checking old successes first** used 24.68% of the bank on average. Projecting the next decision used 37.65%. Both matched the full-bank decisions, but an early verdict can be wrong. The risk limit is for one fixed bank and one prespecified decision, not a series of releases.

From the repository root after `uv sync --locked`:

```sh
uv run pytest -q examples/replacement/test_audit.py
uv run python examples/replacement/audit.py --pairs 1 --shuffles 1
```

This prints one pair on ARC-Challenge and GSM8K, one row per allocation rule per task. Omit both flags for the table below. The [replay](audit.py) reads bundled [correctness matrices](../../data/manifest.json) without inference. `passed` is the audit decision, `census_pass` the full-bank answer, and `charged` the number of queries, raised to the entire bank for a wrong verdict.

## Decision and sampling rule

On this **fixed bank** of `N` binary scores, split the questions into `M₁` incumbent successes and `M₀` misses. A candidate can lose `L` old successes and gain `G` new ones. Require **both**:

- `G − L ≥ −floor(N/100)`, at most a one-point absolute accuracy loss;
- `L ≤ floor(0.15 M₁)`, breaking at most 15% of old successes, even if gains offset them.

With no old successes the candidate passes without a query. Otherwise shuffle each stratum independently without replacement. Query up to 16 each, then batches of 32. Selectors see only sizes and revealed flip counts.

- **Proportional** divides a batch by remaining stratum sizes.
- **Losses-first** takes old successes until exhausted.
- **Projected** estimates the final verdict using add-one smoothed flip rates. It tries a balanced batch and the two most one-sided feasible batches, picking the one with the most projected evidence against the opposite verdict. Forecasts decide where to sample, never when to stop.

## The same stopping rule for all three

After `x` observed flips in `n` draws from a stratum of size `M`, compare each feasible total `k` with a uniform mixture over totals 0 through `M`:

```text
E(k) = 1 / ((n+1) × Pr[Hypergeom(M, k, n) = x])
Z(L,G) = E₁(L) × (1 + E₀(G)) / 2
```

The uniform prior on totals makes the mixture count uniform on 0 through `n`. At the true total the likelihood ratio is a nonnegative supermartingale; some outcomes possible under the mixture can be impossible at that total. Under predictable selection only one stream advances per draw, so the product and its half-mixture with the loss-only process remain supermartingales starting at one. See [Waudby-Smith & Ramdas, NeurIPS 2020](https://arxiv.org/abs/2006.04347). By Ville’s inequality, the chance that the true pair ever reaches 20 is at most 5% **per audit**.

Stop if even the best completion fails or the worst passes. Otherwise stop only if **every** feasible pair giving the opposite verdict has `log Z` above `log(20)` by a numerical margin. The margin grows with the scale of the log factorials; it is not a numerical certificate. For each loss total, passing gains form a suffix or the empty set, so prefix and suffix minima avoid a quadratic grid.

For example, suppose the incumbent got all 100 questions right and we checked after each draw instead of in batches. Two losses would fail. With zero losses after 97 draws the audit continues; at 98 it accepts because the evidence against two losses reaches 50. **Both remaining questions could still be losses.** At that true total the chance of leaving both to the end is 1 in 4,950.

The [tests](test_audit.py) check this boundary, an early rejection on a large bank, the minima against direct enumeration and every pair of binary orders for two eight-item strata with one initial draw each and single-item batches.

## Replay and decision

Permute sorted IDs using NumPy’s default generator with seed 2026. Use the first eight disjoint directed pairs, two tasks and two shuffles each. Give all rules the same within-stratum orders. Average charged fractions equally across replays rather than pooling by bank size.

| Rule | Mean fraction charged | Full censuses | Wrong decisions |
|---|---:|---:|---:|
| Losses-first | 24.68% | 0 | 0 |
| Proportional | 35.04% | 2 | 0 |
| Projected | 37.65% | 3 | 0 |

Only 10 of 32 cases passed; they represent repeated views of eight pairs. A strict loss veto makes fast rejection particularly valuable. The historical pairs are **not** successive releases. Zero observed errors are not a guarantee. These results do not transfer to unseen questions, repeated stochastic decoding or multiple simultaneous release decisions. Before building a more elaborate selector, repeat with a different mix of accepted and rejected updates and vary the veto on development data only.
