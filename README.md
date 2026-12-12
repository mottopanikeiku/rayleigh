# rayleigh

**How many questions should both models answer?** [Open the calculator](https://mottopanikeiku.github.io/rayleigh/) or give the Python planner a CSV of right-or-wrong scores.

Say a **five-point** accuracy gap matters. In the [example pilot](examples/gsm8k_qwen7_phi35_pilot.csv), exactly one model was right on 10 of 64 questions. At 80% target power and two-sided alpha 0.05:

| Planning rule | New questions per model | Is 600 enough? |
|---|---:|---|
| Paired, using the sample variance of the score differences | 496 | Yes |
| Paired, allowing for uncertainty in the disagreement rate | **787** | No, short by 187 |
| Independent question sets, using the two pilot accuracies | 611 | No, short by 11 per model |

The calculator uses the **787-question** plan. Both models answer the **same** new questions: 1,574 answers, excluding the pilot. For a fixed gap, more disagreements mean more noise. A small pilot can understate that noise.

## From a pilot

Choose your target gap before looking at scores. From this checkout with [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer (the `rayleigh` package on PyPI is unrelated):

```sh
uv sync --locked
uv run rayleigh --difference 0.05 --pilot examples/gsm8k_qwen7_phi35_pilot.csv --budget 600
```

The example uses greedy answers from Qwen2.5-7B and Phi-3.5-mini on GSM8K. For your own CSV, use exactly `item_id,model_a,model_b`: one unique ID and two `0` or `1` scores per shared question, at least two questions. `--difference 0.05` means five percentage points, not a 5% relative change.

- `paired_items_per_model` uses the sample variance of signed differences. `unpaired_items_per_model` uses the sum of the two binomial variances. If an estimate is zero or [incompatible with the target gap](docs/method.md#planning-from-a-new-pilot), that plan and its budget projection are `null`. The raw estimate stays in the output.
- `bound_items_per_model` uses a one-sided 95% upper confidence bound on disagreement as a conservative variance. A five-point gap requires at least 5% disagreement. If the gap exceeds the bound, both paired plans are `null`. If the [comparison is indeterminate](docs/method.md#planning-from-a-new-pilot), both are withheld with an explanation. `difference_decimal` preserves the pilot target before rounding.
- `--budget` adds projected power at the target, not a cap. Its `minimum_detectable_difference` holds variance fixed; the new gap need not be feasible. Likewise `--variance` without a pilot is a Gaussian sensitivity calculation, not a binary feasibility check.

All three are Gaussian projections for independent questions. `--groups` reports a cluster standard error for the pilot; it does not adjust the plans. For independent RL training seeds, see [mendel](https://github.com/mottopanikeiku/mendel).

From Python the package is `eval_power`:

```python
from eval_power import discordance_upper_bound, read_paired_csv, required_items

item_ids, scores = read_paired_csv("examples/gsm8k_qwen7_phi35_pilot.csv")
discordant = int((scores[:, 0] != scores[:, 1]).sum())
upper = discordance_upper_bound(discordant, len(item_ids))
n = required_items(0.05, upper) if 0.05 <= upper else None  # 787
```

For a small study, run [`uv run python examples/plan_from_pilot.py`](examples/plan_from_pilot.py). **If** the true disagreement rate were 10/64, exact McNemar power at the five-point gap would be about 78% at 496 questions and 94% at 787. Those are two budgets checked under the same assumed truth, not guarantees from the pilot.

## How much does the rule matter?

Five simulations measured the original rules **without** today’s feasibility checks. The target was 80% power. With 128-question pilots:

- At 1% and 5% disagreement, the sample-variance rule detected the target gap 59% and 72% of the time. The upper-bound rule reached about 95% in both designs. It can be expensive: at 1% disagreement with just 32 pilot questions, every bound plan exceeded 20,000 questions.
- At 20% and 50% disagreement, the sample-variance rule reached 77–78%. At 80% disagreement and a 60-point gap, even the **true** variance gave a 10-question Gaussian plan with only 47.5% exact power. The exact plan needed 18 questions.

Using the pilot’s observed gap as the target instead detected the real difference only 15–68% of the time.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/hero-dark.svg"><img alt="Detection rates for five sample-size rules across five paired-evaluation designs" src="docs/hero-light.svg" width="760"></picture>

Each column is one design. **q** is the disagreement rate; the effect is the true accuracy gap. Undefined plans and plans above the 20,000-question cap count as misses.

## A different decision: can a replacement break too many old successes?

If the incumbent already answered an entire question bank, query the candidate in batches and check both net accuracy and lost successes. The [offline replacement audit](examples/replacement/README.md) compares three allocation rules with one stopping rule. It addresses the fixed bank only, not power on future questions.

## On real models

Six small models (Qwen2.5 1.5B, 3B and 7B, SmolLM2 1.7B, Phi-3.5-mini, Mistral-7B-v0.3) answered GSM8K and ARC-Challenge. A 64-question pilot planned each comparison, and fresh questions found a difference in 23 of 27. The gaps were large (median 17 points), so this is a sanity check rather than a test of the hard cases.

![Pilot variance and paired accuracy differences on new questions](figures/prospective.svg)

In a separate analysis of 54,985 historical Chatbot Arena votes, only 4 of 54 adjacent model pairs had a 95% interval that excluded zero.

## Tests

```sh
uv run pytest -q tests/test_cli.py tests/test_io.py examples/replacement/test_audit.py
node --test site/math.test.mjs site/format.test.mjs
```

With Playwright and Chromium installed, run `node site/check-browser.mjs <local-calculator-url>` against a locally served calculator to test history restoration and mode changes.

## Methods and evidence

See [the methods](docs/method.md) for exact power, experiment designs and reproduction. The [MIT license](LICENSE) covers the code. It does not grant blanket permission to redistribute the evidence:

- The [historical correctness matrices](data/manifest.json) come from tinyBenchmarks. No separate matrix-specific grant was found; the underlying benchmarks have different terms, including unresolved questions about derived data.
- The [Chatbot Arena aggregates](data/arena_manifest.json) contain vote counts, not conversations. The source card declares Apache-2.0.
- The six-model study includes saved completions. Check the [protocol’s model terms](results/prospective/protocol.json), including Qwen2.5-3B’s non-commercial research license, and the benchmark terms before reuse.
