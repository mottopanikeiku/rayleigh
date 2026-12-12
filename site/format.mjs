export function formatDecimal(value, places) {
  const rounded = Number(value.toFixed(places));
  // Keep small nonzero values visible instead of describing them as zero.
  return String(rounded === 0 && value !== 0 ? Number(value.toPrecision(3)) : rounded);
}

export const formatPercent = (value, places = 1) => `${formatDecimal(value * 100, places)}%`;
export const formatPointGap = (delta) => String(Number((Math.abs(delta) * 100).toPrecision(6)));

// The integer decision uses unrounded power. Do not print a miss as a hit,
// or a finite Gaussian projection as certainty, even if the CDF rounded to 1.
export function formatPower(achieved, target) {
  if (achieved < target && formatPercent(achieved, 2) === formatPercent(target, 2)) {
    return `Just below ${formatPercent(target, 6)}`;
  }
  if (achieved >= 0.99995) return '>99.99%';
  return `≈${formatPercent(achieved, 2)}`;
}
