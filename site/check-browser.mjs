// With Playwright installed, pass a locally served calculator URL and optionally a Chromium path.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const { chromium } = createRequire(import.meta.url)('playwright');
const [url, executablePath] = process.argv.slice(2);
const browser = await chromium.launch({ chromiumSandbox: true, executablePath });
try {
  const page = await browser.newPage({ colorScheme: 'light' });
  const text = (id) => page.locator(`#${id}`).innerText();
  const submit = () => page.getByRole('button', { name: 'View result' }).click();
  const back = async () => {
    // Use a real second document. Chromium restores controls on history traversal
    // even when it has to create a new calculator document rather than thaw it.
    await page.goto(new URL('style.css', url).href);
    await page.goBack();
    assert.equal(await page.inputValue('#theme'), 'dark');
    assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
  };

  await page.goto(url);
  await page.selectOption('#theme', 'dark');
  await page.fill('#pilot-disagreements', '0');
  await back();
  assert.equal(await page.inputValue('#pilot-disagreements'), '0');
  assert.equal(await page.isVisible('#plan'), false);
  assert.match(await text('plan-error'), /No paired plan/);
  await submit();
  assert.equal(await page.isVisible('#plan'), false);

  await page.fill('#pilot-disagreements', '10');
  await page.fill('#gap', '2');
  await page.fill('#available', '1000');
  await back();
  assert.equal(await page.inputValue('#gap'), '2');
  assert.equal(await page.isVisible('#plan'), true);
  assert.equal(await text('item-count'), '4,918');
  assert.match(await text('budget-power'), /1,000 available/);
  assert.match(await text('budget-advice'), /3,918 more/);

  await page.selectOption('#input-mode', 'accuracies');
  assert.equal(await page.inputValue('#accuracy-b'), '72');
  assert.equal(await text('item-count'), '4,918');
  await page.fill('#accuracy-b', '68');
  await back();
  assert.equal(await page.isVisible('#gap'), false);
  assert.equal(await page.inputValue('#accuracy-b'), '68');
  assert.equal(await text('item-count'), '4,918');
  await page.selectOption('#input-mode', 'gap');
  assert.equal(await page.inputValue('#gap'), '-2');

  // An autofill or history restore need not dispatch an input event.
  await page.locator('#gap').evaluate(input => { input.value = '5'; });
  await submit();
  assert.equal(await text('item-count'), '787');
  assert.match(await text('budget-advice'), /213 to spare/);

  for (const gap of ['0.00051', '0.00149']) {
    await page.fill('#gap', gap);
    const plan = await text('item-count');
    assert.ok((await text('plan-details')).startsWith(`${gap}-point gap`));
    await page.selectOption('#input-mode', 'accuracies');
    assert.equal(await text('item-count'), plan);
    await page.selectOption('#input-mode', 'gap');
    assert.equal(await page.inputValue('#gap'), gap);
  }

  await page.fill('#pilot-disagreements', '2');
  await page.fill('#pilot-items', '6');
  await page.fill('#available', '10');
  for (const gap of ['72.86616274802475', '72.866162748024755', '72.86616274802476']) {
    await page.fill('#gap', gap);
    const allowed = gap === '72.86616274802475';
    assert.equal(await page.isVisible('#plan'), allowed);
    assert.equal(await page.isVisible('#at-budget'), allowed);
    assert.ok((await text(allowed ? 'plan-details' : 'plan-error')).includes(`${gap}-point gap`));
    if (allowed) {
      assert.equal(await text('item-count'), '11');
      assert.match(await text('budget-advice'), /1 more/);
    } else {
      assert.match(await text('plan-error'), /exceeds.*before rounding/);
    }
    await page.selectOption('#input-mode', 'accuracies');
    assert.equal(await page.isVisible('#plan'), allowed);
    await page.selectOption('#input-mode', 'gap');
    assert.equal(await page.inputValue('#gap'), gap);
    assert.equal(await page.isVisible('#plan'), allowed);
  }
  await page.fill('#gap', '-72.866162748024755');
  await back();
  assert.equal(await page.inputValue('#gap'), '-72.866162748024755');
  assert.equal(await page.isVisible('#plan'), false);
  assert.match(await text('plan-error'), /exceeds.*before rounding/);
  await page.fill('#pilot-items', '129');
  await page.fill('#pilot-disagreements', '0');
  await page.fill('#gap', String(100 * (1 - 0.05 ** (1 / 129))));
  assert.match(await text('plan-error'), /indeterminate/);
  assert.equal(await page.isVisible('#at-budget'), false);

  await page.setViewportSize({ width: 375, height: 800 });
  await page.fill('#gap', '5');
  await page.fill('#pilot-items', '999');
  await page.fill('#pilot-disagreements', '965');
  const ticks = await page.locator('#ticks span:visible').evaluateAll(labels =>
    labels.map(label => label.getBoundingClientRect().toJSON()));
  assert.ok(ticks.length >= 2);
  for (let i = 1; i < ticks.length; i++) assert.ok(ticks[i - 1].right <= ticks[i].left);
} finally {
  await browser.close();
}
