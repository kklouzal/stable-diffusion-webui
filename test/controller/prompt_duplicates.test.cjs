// Run with node --test on a development machine with Playwright and its Chromium browser.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const { chromium } = require('playwright');

const html = fs.readFileSync(path.join(__dirname, '../../controller/templates/index.html'), 'utf8');

async function openPrompts(browser, prompt, negative = '') {
  const page = await browser.newPage();
  await page.route('http://controller.test/**', async route => {
    const url = new URL(route.request().url());
    if (url.pathname === '/') return route.fulfill({ contentType: 'text/html', body: html });
    if (url.pathname === '/api/status') return route.fulfill({ json: {
      ok: true, synced: true, presets: [], settings_summary: { prompt, negative_prompt: negative },
    } });
    if (url.pathname === '/api/booru-tags/lookup') return route.fulfill({ json: {
      ok: true, results: route.request().postDataJSON().chunks.map(text => ({ cache_key: text, status: 'unknown' })),
    } });
    return route.fulfill({ json: { ok: true, items: [], options: {}, errors: {} } });
  });
  await page.goto('http://controller.test/');
  await page.locator('[data-tab="prompts"]').click();
  return page;
}

test('duplicate shading includes the winner and survives other highlights; fix keeps the strongest tag in place', async () => {
  const browser = await chromium.launch();
  try {
    const page = await openPrompts(browser, 'iris, ((iris)), (iris), IRIS, (((glow))), (glow:2), mist, MIST, portrait', 'iris, (iris), lowres');
    const editor = page.locator('#positivePromptEditor');
    const fix = page.locator('#positivePromptIssues [data-action="dedupe"]');
    await editor.locator('.prompt-duplicate.prompt-conflict.prompt-booru-unknown').first().waitFor();
    assert.match(await fix.textContent(), /^5 duplicates/);  // five removable copies, eight highlighted occurrences
    const marked = editor.locator('.prompt-duplicate');
    assert.equal(await marked.count(), 8);
    assert.deepEqual(await editor.locator('.prompt-kept').allTextContents(), ['((iris))', '(glow:2)', 'mist']);
    const strongest = editor.getByText('((iris))', { exact: true });
    await strongest.hover();
    assert.match(await strongest.getAttribute('title'), /weight 1\.21 .*kept/);
    const fills = await marked.evaluateAll(nodes => nodes.map(node => getComputedStyle(node).backgroundColor));
    const otherFill = await editor.getByText('portrait', { exact: true }).evaluate(node => getComputedStyle(node).backgroundColor);
    assert.equal(new Set(fills).size, 1);
    assert.notEqual(fills[0], otherFill);
    await fix.click();
    assert.equal(await page.locator('#positivePromptInput').inputValue(), '((iris)), (glow:2), mist, portrait');
    assert.equal(await marked.count(), 0);
    assert.equal(await fix.count(), 0);
    assert.equal(await page.locator('#negativePromptEditor .prompt-duplicate').count(), 2);
    await page.locator('#negativePromptIssues [data-action="dedupe"]').click();
    assert.equal(await page.locator('#negativePromptInput').inputValue(), '(iris), lowres');
    await page.close();

    const structured = await openPrompts(browser, 'cat, [cat, dog:bird:0.5], (cloud, ((CAT)), wind), BREAK, cat, cat, real photo, photorealistic, AND, [mist], mist, [mist|fog]');
    await structured.locator('#positivePromptIssues [data-action="dedupe"]').click();
    assert.equal(await structured.locator('#positivePromptInput').inputValue(),
      '[cat, dog:bird:0.5], (cloud, ((CAT)), wind), BREAK, cat, real photo, photorealistic, AND, mist, [mist|fog]');
  } finally {
    await browser.close();
  }
});

test('grouping moves aliases inside the strongest attention scope on each side', async () => {
  const browser = await chromium.launch();
  try {
    const negative = '(((cartoon))), (anime:2.5), [illustration], AND, cartoon, BREAK, anime, [realism, sea:photorealistic:0.5]';
    const page = await openPrompts(browser, 'real photo, foreground, (fog, ((photorealistic)), grass:1.2), [realism], horizon', negative);
    const button = side => page.locator(`#${side}PromptIssues [data-action="group-synonyms"]`);
    const prompt = side => page.locator(`#${side}PromptInput`).inputValue();
    await button('positive').click();
    const expected = 'foreground, (fog, ((photorealistic, real photo, realism)), grass:1.2), horizon';
    assert.equal(await prompt('positive'), expected);
    assert.equal(await prompt('negative'), negative);
    await button('positive').click();
    assert.equal(await prompt('positive'), expected);
    await button('negative').click();
    assert.equal(await prompt('negative'), '(anime, cartoon, illustration:2.5), AND, cartoon, BREAK, anime, [realism, sea:photorealistic:0.5]');
    assert.equal(await prompt('positive'), expected);
  } finally {
    await browser.close();
  }
});
