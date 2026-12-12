// Two-sided Gaussian planning, matching src/eval_power/stats.py.
import { formatPercent } from './format.mjs';

const finite = (value, name) => {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new RangeError(`${name} must be a finite number.`);
  }
  return value;
};

export function normalCDF(x) {
  finite(x, 'Normal argument');
  const a = Math.abs(x);
  let tail;
  if (a < 2) {
    // Integral of the normal density as a positive, convergent series.
    let term = a;
    let sum = term;
    for (let k = 1; k < 500; k++) {
      term *= a * a / (2 * k + 1);
      sum += term;
      if (term <= sum * Number.EPSILON) break;
    }
    tail = 0.5 - Math.exp(-a * a / 2) / Math.sqrt(2 * Math.PI) * sum;
  } else {
    // Laplace's continued fraction for the normal tail (Mills ratio).
    let denominator = a;
    for (let k = 200; k >= 1; k--) denominator = a + k / denominator;
    tail = Math.exp(-a * a / 2) / Math.sqrt(2 * Math.PI) / denominator;
  }
  tail = Math.max(0, Math.min(0.5, tail));
  return x < 0 ? tail : 1 - tail;
}

export function normalQuantile(p) {
  finite(p, 'Probability');
  if (!(p > 0 && p < 1)) throw new RangeError('Probability must be between 0 and 1.');
  // Work in the lower tail, avoiding cancellation for small alpha.
  const lowerProbability = p > 0.5 ? 1 - p : p;
  let lower = -40;
  let upper = 0;
  for (let k = 0; k < 100; k++) {
    const middle = (lower + upper) / 2;
    if (normalCDF(middle) < lowerProbability) lower = middle;
    else upper = middle;
  }
  const result = (lower + upper) / 2;
  return p > 0.5 ? -result : result;
}

function validatePlan(delta, variance, alpha) {
  finite(delta, 'Gap');
  finite(variance, 'Variance');
  finite(alpha, 'Alpha');
  if (Math.abs(delta) > 1) throw new RangeError('The absolute gap cannot exceed 100 percentage points.');
  if (!(variance > 0)) throw new RangeError('These assumptions give no positive variance. Choose a non-degenerate comparison.');
  if (!(alpha > 0 && alpha < 1)) throw new RangeError('Alpha must be between 0 and 1.');
}

function normalPower(delta, variance, n, z) {
  const noncentrality = Math.abs(delta) * Math.sqrt(n) / Math.sqrt(variance);
  return normalCDF(-z - noncentrality) + normalCDF(noncentrality - z);
}

export function gaussianPower(delta, variance, n, alpha = 0.05) {
  validatePlan(delta, variance, alpha);
  if (!Number.isSafeInteger(n) || n <= 0) throw new RangeError('Item count must be a positive safe integer.');
  return normalPower(delta, variance, n, -normalQuantile(alpha / 2));
}

export function requiredItems(delta, variance, alpha = 0.05, power = 0.8) {
  validatePlan(delta, variance, alpha);
  finite(power, 'Power');
  if (delta === 0) throw new RangeError('Choose a nonzero meaningful gap; equal accuracies have no finite budget.');
  if (!(power > alpha && power < 1)) throw new RangeError('Power must exceed alpha and be less than 1.');
  const z = -normalQuantile(alpha / 2);
  // The same monotone integer correction used by Python; no rounded closed-form shortcut.
  let upper = 1;
  while (normalPower(delta, variance, upper, z) < power) {
    if (upper > Number.MAX_SAFE_INTEGER / 2) {
      upper = Number.MAX_SAFE_INTEGER;
      if (normalPower(delta, variance, upper, z) < power) {
        throw new RangeError('Item budget exceeds the safe integer range. Choose a larger gap.');
      }
      break;
    }
    upper *= 2;
  }
  let lower = 0;
  while (upper - lower > 1) {
    const middle = lower + Math.floor((upper - lower) / 2);
    if (normalPower(delta, variance, middle, z) >= power) upper = middle;
    else lower = middle;
  }
  return upper;
}

// Bound work on the UI thread, including for inputs pasted in scientific notation.
export const MAX_PILOT_ITEMS = 10_000_000;

// Start at a mode, not at P(X=0), which can underflow. On either side the
// weights decrease; even n omitted terms below 1e-24 sum to less than 1e-16.
// Both the inversion and the plot use this same binomial distribution.
function binomialWeights(n, p, visit) {
  const mode = Math.floor((n + 1) * p);
  visit(mode, 1);
  let total = 1;
  let weight = 1;
  for (let i = mode; i > 0; i--) {
    weight *= (i * (1 - p)) / ((n - i + 1) * p);
    if (weight < 1e-24) break;
    visit(i - 1, weight);
    total += weight;
  }
  weight = 1;
  for (let i = mode; i < n; i++) {
    weight *= ((n - i) * p) / ((i + 1) * (1 - p));
    if (weight < 1e-24) break;
    visit(i + 1, weight);
    total += weight;
  }
  return total;
}

function binomialCDF(k, n, p) {
  let left = 0;
  const total = binomialWeights(n, p, (i, weight) => {
    if (i <= k) left += weight;
  });
  return left / total;
}

// Bin counts for display, never across the observed cutoff. The outermost
// bars collect the tails, so zooming in on the mode does not discard mass.
export function pilotHistogram(discordant, n, bound) {
  if (discordant === n) return [{ first: n, last: n, probability: 1 }];
  const mean = n * bound;
  const sd = Math.sqrt(mean * (1 - bound));
  const width = Math.max(1, Math.ceil(sd / 5));
  const split = discordant + 1;
  const low = Math.max(-Math.ceil(split / width), Math.floor((mean - 4 * sd - split) / width));
  const high = Math.min(Math.floor((n - split) / width), Math.ceil((mean + 4 * sd - split) / width));
  const mass = new Float64Array(high - low + 1);
  const total = binomialWeights(n, bound, (i, weight) => {
    const index = Math.floor((i - split) / width);
    mass[Math.max(low, Math.min(high, index)) - low] += weight;
  });
  return Array.from(mass, (weight, i) => ({
    first: i === 0 ? 0 : split + (low + i) * width,
    last: i === mass.length - 1 ? n : split + (low + i + 1) * width - 1,
    probability: weight / total,
  }));
}

// One-sided Clopper-Pearson upper bound on disagreement, matching
// discordance_upper_bound in src/eval_power/stats.py.
export function discordanceUpperBound(discordant, n, confidence = 0.95) {
  if (!Number.isSafeInteger(n) || n < 1) throw new RangeError('Pilot items must be a whole number of at least 1.');
  if (n > MAX_PILOT_ITEMS) throw new RangeError('The browser supports up to 10,000,000 pilot items.');
  if (!Number.isSafeInteger(discordant) || discordant < 0 || discordant > n) {
    throw new RangeError('Pilot disagreements must be a whole number between 0 and the pilot size.');
  }
  finite(confidence, 'Confidence');
  if (!(confidence > 0 && confidence < 1)) throw new RangeError('Confidence must be between 0 and 1.');
  if (discordant === n) return 1;
  const tail = 1 - confidence;
  if (discordant === 0) return -Math.expm1(Math.log(tail) / n);
  // The bound is the q at which seeing this few disagreements has probability 1 - confidence.
  let lower = 0;
  let upper = 1;
  for (let k = 0; k < 100; k++) {
    const middle = (lower + upper) / 2;
    if (middle <= lower || middle >= upper) break;
    if (binomialCDF(discordant, n, middle) > tail) lower = middle;
    else upper = middle;
  }
  return (lower + upper) / 2;
}

// 30 decimal places in percentage points = 32 in a probability. Bound both
// the coefficient and the exponent before doing any integer arithmetic.
const scale = 10n ** 32n;
function decimalUnits(value, places) {
  const text = String(value);
  if (!text || text.length > 128) return null;
  const [mantissa, exponent = 0] = text.split(/e/i);
  const [whole, fraction = ''] = mantissa.split('.');
  const digits = (whole + fraction).replace(/0+$/, '');
  if (!digits || digits === '-') return 0n;
  const shift = places + Number(exponent) + whole.length - digits.length;
  if (shift < 0 || shift > 32) return null;
  return BigInt(digits) * 10n ** BigInt(shift);
}

export const pointUnits = text => decimalUnits(text, 30);

export function pointText(units) {
  const digits = (units < 0n ? -units : units).toString().padStart(31, '0');
  const fraction = digits.slice(-30).replace(/0+$/, '');
  return (units < 0n ? '-' : '') + digits.slice(0, -30) + (fraction ? `.${fraction}` : '');
}

// Same bounded comparison as _allows_gap in the CLI. The guard band selects
// a more precise calculation; it never makes an above-bound gap feasible.
export function pilotAllows(delta, bound, k, n, exactGap) {
  if (exactGap == null) {
    // Extra decimal places can round to exactly 100 points. Never use
    // that rounded value to waive the domain or precision check.
    const gap = Math.abs(delta);
    if (gap > 1) return false;
    if (Math.abs(gap - bound) <= 1e-12 + 2 * Number.EPSILON) return null;
    return gap < bound;
  }
  const hits = exactGap < 0n ? -exactGap : exactGap;
  if (hits > scale) return false;
  if (k === n && bound === 1) return true;
  if (hits === scale) return false;
  const upper = decimalUnits(bound, 32);
  if (upper === null) return null;
  const distance = hits - upper;
  const tolerance = 10n ** 20n; // 10^-12 in the same units as the exact input.
  if (distance < -tolerance) return true;
  if (distance > tolerance) return false;
  if (!(0 <= k && k < n && n <= 128)) return null;

  // P[Binomial(n, gap) <= k] >= 1/20, without rounding either side.
  const misses = scale - hits;
  let term = misses ** BigInt(n);
  let total = term;
  for (let i = 1; i <= k; i++) {
    term = term * BigInt(n - i + 1) * hits / (BigInt(i) * misses);
    total += term;
  }
  return 20n * total >= scale ** BigInt(n);
}

export function pilotConflict(delta, bound, k, n, exactGap = decimalUnits(delta, 32)) {
  const allowed = pilotAllows(delta, bound, k, n, exactGap);
  if (allowed) return null;
  if (allowed === null) {
    return 'No paired plan. The disagreement check is indeterminate: the gap is too close to the 95% upper bound. Exact comparison supports up to 128 pilot questions and 30 decimal places in points.';
  }
  const needed = formatPercent(Math.abs(delta), 9);
  const upper = formatPercent(bound, 9);
  if (needed === upper) {
    const target = exactGap === null ? 'The gap' : `The ${pointText(exactGap < 0n ? -exactGap : exactGap)}-point gap`;
    return `No paired plan. ${target} exceeds the pilot’s 95% upper bound before rounding. At this gap, the chance of a count this low is below 5%.`;
  }
  return `No paired plan. This gap needs at least ${needed} disagreement, above the pilot’s 95% upper bound (${upper}). Check the counts or revisit the target. The pilot is evidence, not proof.`;
}

export function comparisonVariance({ pa, pb, paired, dependence = 'correlation', rho = 0, discordance, pilotItems, pilotDisagreements }) {
  finite(pa, 'Model A accuracy');
  finite(pb, 'Model B accuracy');
  if (pa < 0 || pa > 1 || pb < 0 || pb > 1) throw new RangeError('Accuracies must be between 0% and 100%.');
  const independent = pa * (1 - pa) + pb * (1 - pb);
  const minDiscordance = Math.abs(pa - pb);
  const maxDiscordance = Math.min(pa + pb, 2 - pa - pb);
  if (!paired) return { variance: independent, discordance: null, minDiscordance, maxDiscordance };
  if (dependence === 'pilot') {
    const bound = discordanceUpperBound(pilotDisagreements, pilotItems);
    const a = decimalUnits(pa, 32);
    const b = decimalUnits(pb, 32);
    const conflict = pilotConflict(minDiscordance, bound, pilotDisagreements, pilotItems,
      a === null || b === null ? null : b - a);
    if (conflict) throw new RangeError(conflict);
    return { variance: bound, discordance: bound, minDiscordance, maxDiscordance };
  }
  let q;
  if (dependence === 'discordance') {
    q = finite(discordance, 'Discordance');
  } else if (dependence === 'correlation') {
    finite(rho, 'Correlation');
    if (rho < -1 || rho > 1) throw new RangeError('Correlation must be between −1 and 1.');
    const scale = Math.sqrt(pa * (1 - pa) * pb * (1 - pb));
    if (scale === 0) throw new RangeError('Correlation is undefined for a 0% or 100% accuracy. Use discordance instead.');
    q = pa + pb - 2 * (pa * pb + rho * scale);
  } else {
    throw new RangeError('Choose correlation or discordance.');
  }
  const tolerance = 1e-12;
  if (q < minDiscordance - tolerance || q > maxDiscordance + tolerance) {
    throw new RangeError(`These accuracies require discordance between ${formatPercent(minDiscordance, 9)} and ${formatPercent(maxDiscordance, 9)}. Choose a feasible correlation or discordance.`);
  }
  q = Math.max(minDiscordance, Math.min(maxDiscordance, q));
  return { variance: q - (pa - pb) ** 2, discordance: q, minDiscordance, maxDiscordance };
}
