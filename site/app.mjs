import {
  comparisonVariance, discordanceUpperBound, gaussianPower, MAX_PILOT_ITEMS,
  pilotAllows, pilotConflict, pilotHistogram, pointText, pointUnits, requiredItems,
} from './math.mjs';
import { parseCSV } from './csv.mjs';
import { formatDecimal, formatPercent as percent, formatPointGap, formatPower } from './format.mjs';

const element = (id) => document.getElementById(id);
const number = (id) => Number(element(id).value);
const count = new Intl.NumberFormat('en-US').format;
const questions = (n) => `${count(n)} ${n === 1 ? 'question' : 'questions'}`;
const rate = (q) => percent(q, q > 0.999 || q < 0.001 ? 9 : 3);
const form = element('plan-form');
element('pilot-items').max = MAX_PILOT_ITEMS;

function showField(id, shown) {
  element(id).hidden = !shown;
  for (const input of element(id).querySelectorAll('input, select')) input.disabled = !shown;
}

function updateFields() {
  const paired = element('design').value === 'paired';
  const mode = paired ? element('dependence').value : 'unpaired';
  const useGap = element('input-mode').value === 'gap';
  showField('paired-fields', paired);
  for (const field of ['correlation', 'discordance', 'pilot']) showField(`${field}-field`, mode === field);
  showField('gap-field', useGap);
  showField('accuracy-a-field', !useGap || mode !== 'pilot');
  showField('accuracy-b-field', !useGap);
  element('gap-hint').hidden = !useGap;
  return { paired, mode, useGap };
}

// Keep the entered gap intact across changes of units and target mode.
const points = id => pointUnits(element(id).value);
const full = pointUnits('100');

function accuracyGap() {
  const a = points('accuracy-a');
  const b = points('accuracy-b');
  return a === null || b === null ? null : b - a;
}

function switchTarget() {
  const gap = element('gap');
  const a = element('accuracy-a');
  const b = element('accuracy-b');
  if (element('input-mode').value === 'gap') {
    const d = accuracyGap();
    gap.value = d === null ? '' : pointText(d);
  } else {
    const d = points('gap');
    let base = points('accuracy-a');
    if (d === null || base === null) {
      b.value = '';
      return;
    }
    // In pilot mode the hidden baseline can move to keep both scores in range.
    if (a.disabled && d >= -full && d <= full) {
      if (base + d < 0n) base = -d;
      if (base + d > full) base = full - d;
      a.value = pointText(base);
    }
    b.value = pointText(base + d);
  }
}

function applyTheme() {
  const theme = element('theme').value;
  if (theme === 'system') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
}
element('theme').addEventListener('change', applyTheme);

function showBudget(delta, variance, alpha, power, n, paired) {
  if (!element('available').value) return;
  const available = number('available');
  const achieved = gaussianPower(delta, variance, available, alpha);
  const difference = n - available;
  const unit = paired ? '' : ' per model';
  element('budget-power').textContent = `${count(available)} available${unit} · ${formatPower(achieved, power)} power`;
  element('budget-advice').textContent = difference > 0 ? `${count(difference)} more needed${unit}`
    : difference === 0 ? 'Minimum budget met' : `${count(-difference)} to spare${unit}`;
  element('at-budget').classList.toggle('short', difference > 0);
  element('at-budget').hidden = false;
}

function fitTicks() {
  const labels = element('ticks').children;
  if (labels.length < 3) return;
  const end = labels[labels.length - 1].getBoundingClientRect().left;
  let previous = labels[0].getBoundingClientRect().right;
  for (let i = 1; i < labels.length - 1; i++) {
    const { left, right } = labels[i].getBoundingClientRect();
    const fits = left >= previous + 5 && right <= end - 5;
    labels[i].style.visibility = fits ? 'visible' : 'hidden';
    if (fits) previous = right;
  }
}
new ResizeObserver(fitTicks).observe(element('ticks'));

function drawDistribution(k, n, bound) {
  const bins = pilotHistogram(k, n, bound);
  const peak = Math.max(...bins.map(bin => bin.probability));
  const bars = element('bars');
  const ticks = element('ticks');
  bars.replaceChildren();
  ticks.replaceChildren();
  bars.style.setProperty('--cut', `${100 * bins.findIndex(bin => bin.first > k) / bins.length}%`);
  element('tail-label').textContent = k ? `5% · ${count(k)} or fewer` : '5% · none';
  element('rest-label').textContent = `95% · more than ${count(k)}`;
  element('peak').textContent = percent(peak);
  for (const [i, bin] of bins.entries()) {
    const bar = document.createElement('span');
    bar.style.height = `${100 * bin.probability / peak}%`;
    if (bin.last <= k) bar.className = 'tail';
    bars.append(bar);
    // End labels describe the grouped tails. Only label individual interior
    // counts when there is space; the key always identifies the exact split.
    if (i === 0 || i === bins.length - 1 ||
        (n < 1000 && bin.first === bin.last && bin.first % 5 === 0)) {
      const tick = document.createElement('span');
      tick.textContent = bin.first === bin.last ? count(bin.first)
        : i === 0 ? `≤${count(bin.last)}` : `≥${count(bin.first)}`;
      tick.style.left = `${100 * (i + 0.5) / bins.length}%`;
      ticks.append(tick);
    }
  }
}

// Neither the distribution nor its inversion changes when editing the budget.
let lastPilot;
function showPilot(k, n, delta, exactGap, alpha, power) {
  const larger = element('larger-pilot');
  const changed = lastPilot?.n !== n || lastPilot.k !== k;
  if (changed) {
    const bound = discordanceUpperBound(k, n);
    const all = k === n;
    const upper = !all && n * 4 <= MAX_PILOT_ITEMS ? discordanceUpperBound(k * 4, n * 4) : null;
    element('story-title').textContent = all ? 'Every pair disagreed' : `Why not use the observed ${rate(k / n)}?`;
    element('distribution').hidden = all;
    element('pilot-explanation').textContent = all
      ? 'Exactly one model was right on every pilot question. The observed rate and upper bound are both 100%.'
      : `You saw ${count(k)} ${k === 1 ? 'disagreement' : 'disagreements'} in ${questions(n)}. ` +
        `The 95% upper bound is ${rate(bound)}: at that rate, just 5% of pilots this size would see ${k ? `${count(k)} or fewer` : 'none'}.`;
    if (!all) drawDistribution(k, n, bound);
    larger.hidden = upper === null;
    lastPilot = { n, k, bound, upper };
  }
  const { upper, bound } = lastPilot;
  if (upper !== null) {
    const allowed = pilotAllows(delta, upper, k * 4, n * 4, exactGap);
    const outcome = allowed === null ? ', too close to the gap to resolve (indeterminate)'
      : allowed ? ` and the plan to ${questions(requiredItems(delta, upper, alpha, power))}`
      : ', below the disagreement needed for this gap';
    larger.textContent = `At the same rate, ${count(k * 4)} of ${count(n * 4)} would lower the bound to ${rate(upper)}${outcome}.`;
  }
  element('pilot-story').hidden = false;
  if (changed && k !== n) fitTicks();
  const conflict = pilotConflict(delta, bound, k, n, exactGap);
  if (conflict) throw new RangeError(conflict);
  return bound;
}

function calculate() {
  const { paired, mode, useGap } = updateFields();
  const pilot = mode === 'pilot';
  element('answer-heading').textContent = pilot ? 'Paired plan · 95% upper bound'
    : paired ? 'Paired plan · assumed dependence' : 'Independent sets';
  for (const id of ['plan', 'plan-error', 'form-error', 'at-budget', 'pilot-story', 'assumed']) {
    element(id).hidden = true;
  }
  try {
    const invalid = form.querySelector('input:invalid');
    if (invalid) throw new RangeError(`${invalid.labels[0].textContent}: ${invalid.validationMessage}`);
    const exactGap = useGap ? points('gap') : accuracyGap();
    if (exactGap !== null && (exactGap < -full || exactGap > full)) {
      throw new RangeError('The absolute gap cannot exceed 100 percentage points.');
    }
    const delta = (useGap ? number('gap') : exactGap === null
      ? number('accuracy-b') - number('accuracy-a') : Number(pointText(exactGap))) / 100;
    const alpha = number('alpha');
    const power = number('power') / 100;
    let variance;
    if (pilot) {
      variance = showPilot(number('pilot-disagreements'), number('pilot-items'), delta, exactGap, alpha, power);
    } else {
      const pa = number('accuracy-a') / 100;
      let pb;
      if (useGap) {
        const a = points('accuracy-a');
        pb = a === null || exactGap === null ? pa + delta : Number(pointText(a + exactGap)) / 100;
      } else {
        pb = number('accuracy-b') / 100;
      }
      const comparison = comparisonVariance({
        pa, pb, paired, dependence: mode,
        rho: number('correlation'), discordance: number('discordance') / 100,
      });
      variance = comparison.variance;
      element('assumed').textContent = paired
        ? `Exactly one model is right on ${percent(comparison.discordance, 3)} of questions. Subtracting the squared gap gives a variance of ${formatDecimal(variance, 6)}.`
        : `The models answer different, independent questions. The two binomial variances add to ${formatDecimal(variance, 6)}.`;
    }

    const n = requiredItems(delta, variance, alpha, power);
    element('assumed').hidden = pilot;
    const total = element('item-count');
    total.textContent = count(n);
    total.style.setProperty('--digits', total.textContent.length);
    const noun = n === 1 ? 'question' : 'questions';
    element('item-unit').textContent = paired ? `shared ${noun}` : `${noun} per model`;
    element('response-count').textContent = `${count(BigInt(n) * 2n)} answers · pilot excluded`;
    const gap = pilot && exactGap !== null ? pointText(exactGap < 0n ? -exactGap : exactGap) : formatPointGap(delta);
    element('plan-details').textContent = `${gap}-point gap · ${percent(power, 6)} target power · α = ${alpha} (two-sided Gaussian)`;
    showBudget(delta, variance, alpha, power, n, paired);
    // Even unanimous discordant pairs give a two-sided exact p-value of 2^(1-m).
    const minimum = Math.ceil(1 - Math.log2(alpha));
    const warning = element('exact-warning');
    warning.hidden = !paired || Math.min(n, number('available') || n) >= minimum;
    if (!warning.hidden) {
      warning.textContent = `Below ${questions(minimum)}, the exact two-sided McNemar test cannot reject at this alpha, even if every question favors one model.`;
    }
    element('plan').hidden = false;
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    for (const id of ['plan-error', 'form-error']) {
      element(id).textContent = error.message;
      element(id).hidden = false;
    }
  }
}

element('input-mode').addEventListener('input', switchTarget);
form.addEventListener('input', calculate);
form.addEventListener('reset', () => requestAnimationFrame(calculate));
form.addEventListener('submit', (event) => {
  event.preventDefault();
  calculate();
  const result = element('answer');
  result.focus({ preventScroll: true });
  result.scrollIntoView({ block: 'start' });
});
let calibration;
let pilotSummary;
// History traversal can restore controls after module evaluation without input events.
window.addEventListener('pageshow', () => {
  applyTheme();
  calculate();
  renderCalibration();
});

function renderCalibration() {
  if (!calibration || !pilotSummary) return;
  const benchmark = element('benchmark').value;
  const pilot = number('pilot');
  const row = calibration.find((r) => r.benchmark === benchmark && Number(r.pilot_n) === pilot);
  const counts = pilotSummary.rows.find((r) => r.benchmark === benchmark && r.pilot_n === pilot);
  if (!row || !counts) throw new Error('No results for this benchmark and pilot size.');
  const below = Number(row.iid_below_target_95mc_fraction);
  const above = Number(row.iid_above_target_95mc_fraction);
  const uncertain = Math.max(0, 1 - below - above);
  // Interpolated values are numeric fields from local result files.
  element('calibration').innerHTML = `
    <div class="metrics">
      <div class="metric"><h3>Plans reaching 80% power</h3><strong>${percent(counts.reached / counts.evaluated)}</strong><p>${counts.reached} of ${counts.evaluated} plans had an estimated detection rate of at least 80%.</p></div>
      <div class="metric"><h3>Median detection rate</h3><strong>${percent(Number(row.iid_power_median))}</strong><p>The middle half of plans ran from ${percent(Number(row.iid_power_q25))} to ${percent(Number(row.iid_power_q75))}.</p></div>
      <div class="metric"><h3>Clearly below target</h3><strong>${percent(below)}</strong><p>The upper 95% Monte Carlo bound was below 80%.</p></div>
    </div>
    <p>${counts.evaluated} of ${counts.total} plans could be evaluated, while the other ${counts.total - counts.evaluated} had zero pilot gap or variance and are excluded.</p>
    <div class="bar" aria-hidden="true"><span class="below" style="width:${100 * below}%"></span><span class="uncertain" style="width:${100 * uncertain}%"></span><span class="above" style="width:${100 * above}%"></span></div>
    <p class="hint">By their 95% Monte Carlo intervals, ${percent(below)} of plans fall below 80%, ${percent(uncertain)} include 80% and ${percent(above)} are above it. The bar uses these intervals, while the first count uses estimated detection rates.</p>`;
}
for (const id of ['benchmark', 'pilot']) element(id).addEventListener('change', renderCalibration);

try {
  const responses = await Promise.all([fetch('data/calibration.csv'), fetch('data/pilot-summary.json')]);
  if (responses.some((response) => !response.ok)) throw new Error('Calibration files could not be loaded.');
  calibration = parseCSV(await responses[0].text());
  pilotSummary = await responses[1].json();
  renderCalibration();
} catch (error) {
  element('calibration').textContent = `Could not load benchmark results: ${error.message} The data links below are still available.`;
  element('calibration').classList.add('error');
}
