import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { comparisonVariance, discordanceUpperBound, gaussianPower, normalCDF, normalQuantile, pilotConflict, pilotHistogram, pointUnits, requiredItems } from './math.mjs';
import { parseCSV } from './csv.mjs';

const fixture = JSON.parse(await readFile(new URL('./python-fixture.json', import.meta.url), 'utf8'));
for (const [index, c] of fixture.cases.entries()) {
  test(`Python item budget and power ${index}: gap=${c.delta}, v=${c.variance}, alpha=${c.alpha}, power=${c.power}`, () => {
    const n = requiredItems(c.delta, c.variance, c.alpha, c.power);
    assert.ok(Math.abs(n - c.items) <= fixture.item_tolerance, `${n} vs Python ${c.items}`);
    assert.ok(Math.abs(gaussianPower(c.delta, c.variance, c.items, c.alpha) - c.power_at_items) <= fixture.power_absolute_tolerance);
    if (c.items > 1) assert.ok(Math.abs(gaussianPower(c.delta, c.variance, c.items - 1, c.alpha) - c.power_before_items) <= fixture.power_absolute_tolerance);
    assert.ok(gaussianPower(c.delta, c.variance, n, c.alpha) >= c.power);
    if (n > 1) assert.ok(gaussianPower(c.delta, c.variance, n - 1, c.alpha) < c.power);
  });
}
for (const [index, c] of fixture.comparisons.entries()) {
  test(`Python binary variance ${index}`, () => {
    const inputs = { ...c, paired: true };
    const qVariance = comparisonVariance({ ...inputs, dependence: 'discordance' }).variance;
    assert.ok(Math.abs(qVariance - c.paired_variance) <= fixture.variance_absolute_tolerance);
    if (c.rho !== null) assert.ok(Math.abs(comparisonVariance(inputs).variance - c.paired_variance) <= fixture.variance_absolute_tolerance);
    assert.ok(Math.abs(comparisonVariance({ ...inputs, paired: false }).variance - c.unpaired_variance) <= fixture.variance_absolute_tolerance);
  });
}
for (const c of fixture.bounds) {
  test(`Python discordance bound and bound plan: ${c.discordant} of ${c.n}, gap=${c.delta}`, () => {
    const bound = discordanceUpperBound(c.discordant, c.n);
    assert.ok(Math.abs(bound - c.bound) <= fixture.bound_absolute_tolerance, `${bound} vs Python ${c.bound}`);
    const { variance } = comparisonVariance({ pa: 0.5, pb: 0.5 + c.delta, paired: true, dependence: 'pilot', pilotItems: c.n, pilotDisagreements: c.discordant });
    assert.equal(variance, bound);
    assert.ok(Math.abs(requiredItems(c.delta, bound) - c.items) <= fixture.item_tolerance);
  });
}
test('The README pilot plans 787 items at a 5-point gap', () => {
  const { variance } = comparisonVariance({ pa: 0.7, pb: 0.75, paired: true, dependence: 'pilot', pilotItems: 64, pilotDisagreements: 10 });
  assert.equal(requiredItems(0.75 - 0.7, variance), 787);
});
test('Pilot bound plans require enough possible disagreement for either sign of the gap', () => {
  const pilot = { paired: true, dependence: 'pilot', pilotDisagreements: 1, pilotItems: 128 };
  for (const [pa, pb] of [[0.7, 0.75], [0.75, 0.7]]) {
    assert.throws(() => comparisonVariance({ ...pilot, pa, pb }), /No paired plan/);
  }
  const upper = discordanceUpperBound(1, 128);
  assert.equal(comparisonVariance({ ...pilot, pa: 0.5, pb: 0.5 + upper - 1e-14 }).variance, upper);
  assert.throws(() => comparisonVariance({ ...pilot, pa: 0.5, pb: 0.5 + upper + 1e-14 }), /exceeds/);
  // With zero disagreements in one trial the upper bound is exactly 0.95.
  const one = { ...pilot, pilotItems: 1, pilotDisagreements: 0, pa: 0 };
  assert.equal(comparisonVariance({ ...one, pb: 0.95 }).variance, 0.95);
  assert.throws(() => comparisonVariance({ ...one, pb: 0.9500000000000001 }), /No paired plan/);
  const { variance } = comparisonVariance({ ...pilot, pa: 0.7, pb: 0.75, pilotItems: 64 });
  assert.equal(requiredItems(0.05, variance), 227);
});
test('Only the first decimal gap has a binomial tail of at least 5% for two of six', () => {
  const bound = discordanceUpperBound(2, 6);
  for (const gap of ['72.86616274802475', '72.866162748024755', '72.86616274802476', '-7.2866162748024755e1']) {
    const delta = Number(gap) / 100;
    const conflict = pilotConflict(delta, bound, 2, 6, pointUnits(gap));
    if (gap === '72.86616274802475') {
      assert.equal(conflict, null);
      assert.equal(requiredItems(delta, bound), 11);
    } else {
      assert.match(conflict, /exceeds.*before rounding/);
    }
  }
});
test('Unresolved pilot bounds do not confer feasibility', () => {
  for (const n of [129, 10_000_000]) {
    const upper = discordanceUpperBound(0, n);
    assert.match(pilotConflict(upper, upper, 0, n), /indeterminate/);
    assert.equal(pilotConflict(1, 1, n, n), null);
  }
  const bound = discordanceUpperBound(2, 6);
  for (const text of ['72.8661627480247500000000000000001', '72.86616274802475' + '0'.repeat(10000)]) {
    assert.match(pilotConflict(Number(text) / 100, bound, 2, 6, pointUnits(text)), /indeterminate/);
  }
});
test('The decimal guard band includes both edges, even after binary rounding', () => {
  const bound = 0.35947961653655347;
  for (const text of ['35.947961653555347', '35.947961653555348', '-35.947961653755347']) {
    assert.match(pilotConflict(Number(text) / 100, bound, 37, 129, pointUnits(text)), /indeterminate/);
  }
  const lower = '35.947961653555346';
  const higher = '35.947961653755348';
  assert.equal(pilotConflict(Number(lower) / 100, bound, 37, 129, pointUnits(lower)), null);
  assert.match(pilotConflict(Number(higher) / 100, bound, 37, 129, pointUnits(higher)), /exceeds/);
});
test('Unanimous discordance cannot admit an out-of-domain decimal', () => {
  for (const sign of ['', '-']) {
    const text = `${sign}100.0000000000000000000000000000001`;
    assert.match(pilotConflict(Number(text) / 100, 1, 2, 2, pointUnits(text)), /indeterminate/);
    assert.equal(pilotConflict(Number(text) / 100, 1, 2, 2, pointUnits(`${sign}100`)), null);
  }
});
test('Pilot plot preserves the 5% tail, even when many counts share a bar', () => {
  for (const [k, n] of [[0, 1], [0, 64], [10, 64], [1, 1000000], [500000, 1000000], [999999, 1000000]]) {
    const bound = discordanceUpperBound(k, n);
    const bins = pilotHistogram(k, n, bound);
    assert.equal(bins[0].first, 0);
    assert.equal(bins.at(-1).last, n);
    let tail = 0;
    let total = 0;
    for (const [i, bin] of bins.entries()) {
      if (i) assert.equal(bin.first, bins[i - 1].last + 1);
      assert.ok(bin.first > k || bin.last <= k);
      if (bin.last <= k) tail += bin.probability;
      total += bin.probability;
    }
    assert.ok(Math.abs(tail - 0.05) < 1e-9);
    assert.ok(Math.abs(total - 1) < 1e-12);
  }
});

test('Large near-unanimous pilots agree with analytic binomial limits', () => {
  const n = 10000000;
  // P(X <= n-1) = 1 - q^n; P(X <= 1) = (1-q)^(n-1) * (1+(n-1)*q).
  assert.ok(Math.abs(discordanceUpperBound(n - 1, n) - 0.95 ** (1 / n)) < 1e-15);
  const q = discordanceUpperBound(1, n);
  assert.ok(Math.abs(Math.exp((n - 1) * Math.log1p(-q)) * (1 + (n - 1) * q) - 0.05) < 1e-12);
  assert.throws(() => discordanceUpperBound(5e11, 1e12), /browser/);
});

test('Normal CDF tails and inverse', () => {
  assert.equal(normalCDF(0), 0.5);
  for (const p of [1e-8, 1e-6, 0.025, 0.1, 0.5, 0.8, 0.99, 1 - 1e-8]) {
    assert.ok(Math.abs(normalCDF(normalQuantile(p)) - p) < 1e-14);
  }
  assert.ok(normalCDF(-8) > 0);
  assert.ok(Math.abs(normalQuantile(0.025) + 1.959963984540054) < 1e-12);
});
test('Invalid or impossible plans are refused', () => {
  for (const args of [[0, 0.2], [0.01, 0], [0.01, -1], [NaN, 0.2], [0.01, 0.2, 0], [0.01, 0.2, 1], [0.01, 0.2, 0.05, 0.05], [0.01, 0.2, 0.05, 1], [1.1, 0.2], [true, 0.2]]) {
    assert.throws(() => requiredItems(...args), RangeError);
  }
  assert.throws(() => requiredItems(1e-100, 0.2), /safe integer/);
  assert.throws(() => gaussianPower(0.1, 0.2, 1.5), /integer/);
  assert.throws(() => comparisonVariance({ pa: 0.1, pb: 0.9, paired: true, rho: 0.9 }), /require discordance/);
  assert.throws(() => comparisonVariance({ pa: 0.7, pb: 0.72, paired: true, dependence: 'discordance', discordance: 0.01 }), /require discordance/);
  assert.throws(() => comparisonVariance({ pa: 0, pb: 0.5, paired: true, rho: 0 }), /undefined/);
  assert.throws(() => comparisonVariance({ pa: 0.7, pb: 1.01, paired: false }), /Accuracies/);
  for (const [discordant, n] of [[1, 0], [-1, 10], [11, 10], [1.5, 10], [1, 2.5], [NaN, 10]]) {
    assert.throws(() => discordanceUpperBound(discordant, n), RangeError);
  }
});
test('CSV quoting, CRLF, and blank lines', () => {
  assert.deepEqual(parseCSV('a,b\r\n"x,y","quoted ""word"""\r\n\r\n'), [{ a: 'x,y', b: 'quoted "word"' }]);
  assert.throws(() => parseCSV('a,b\n1'), /header/);
});
