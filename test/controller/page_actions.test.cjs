// Run with node --test, Playwright and Chromium. All controller requests are intercepted.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const { chromium } = require('playwright');
const VIDEO_MODELS = require('./video_models.cjs');

const html = fs.readFileSync(path.join(__dirname, '../../controller/templates/index.html'), 'utf8');
const svg = (name, width = 40, height = 80) => `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><title>${name}</title><rect width="100%" height="100%"/></svg>`;
const galleryItem = { id: 'g1', name: 'source.svg', rel_path: 'source.svg', thumb_url: '/api/gallery/thumb/g1' };

// Opens the page on fixture responses; `answer(url, request)` may return a route.fulfill() argument to override one.
async function withPage(answer, run) {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1400, height: 900 }, acceptDownloads: true });
    const pageErrors = [];
    page.on('pageerror', err => pageErrors.push(String(err)));
    await page.route('http://controller.test/**', route => {
      const request = route.request();
      const url = new URL(request.url());
      const custom = answer(url, request);
      if (custom) return route.fulfill(custom);
      if (url.pathname === '/') return route.fulfill({ contentType: 'text/html', body: html });
      if (url.pathname === '/api/status') return route.fulfill({ json: {
        ok: true, synced: true, presets: [], settings_summary: { positive_prompt: 'cat', loras: [] },
        last_input_original_url: '/files/last-input-original?t=A', last_input_url: '/files/last-input?t=A', last_result_url: '/files/last-result?t=1',
      } });
      if (url.pathname === '/api/gallery') return route.fulfill({ json: { ok: true, enabled: true, total: 1, offset: 0, items: [galleryItem] } });
      if (url.pathname === '/api/gallery/select/g1') return route.fulfill({ json: { ok: true, source_url: '/files/gallery-source' } });
      if (url.pathname.startsWith('/files/') || url.pathname.startsWith('/api/gallery/thumb/')) {
        const name = `${url.pathname}-${url.searchParams.get('t') || ''}`;
        return route.fulfill({ contentType: 'image/svg+xml', body: svg(name), headers: { 'Content-Disposition': `inline; filename="${path.basename(url.pathname)}.svg"` } });
      }
      return route.fulfill({ json: { ok: true, items: [], results: [], options: {}, errors: {} } });
    });
    await page.goto('http://controller.test/');
    await page.locator('#rightContent img.preview').waitFor();
    await page.locator('#imgLeftContent img.preview').waitFor();
    await run(page);
    assert.deepEqual(pageErrors, []);
  } finally {
    await browser.close();
  }
}

test('a saved image is greyed in both panes until another image replaces it', () => withPage(() => null, async page => {
  const saveOutput = page.locator('[data-save-image="rightContent"]');
  const saveInput = page.locator('[data-save-image="imgLeftContent"]');
  const inputIsNow = saved => page.waitForFunction(expected => document.querySelector('#imgLeftContent img.preview')?.src.startsWith('blob:')
    && document.querySelector('[data-save-image="imgLeftContent"]').disabled === expected, saved);
  const dragOutputTo = target => page.locator('#rightContent img.preview').dragTo(page.locator(target));

  // An output that was not saved yet stays savable as the input.
  await dragOutputTo('#imgDropzone');
  await inputIsNow(false);

  const [download] = await Promise.all([page.waitForEvent('download'), saveOutput.click()]);
  assert.equal(download.suggestedFilename(), 'last-result.svg');
  assert.match(fs.readFileSync(await download.path(), 'utf8'), /last-result-1</);
  await page.waitForFunction(() => document.querySelector('[data-save-image="rightContent"]').disabled);
  assert.equal(await saveInput.isEnabled(), true);

  await page.locator('[data-use-image="rightContent"]').click();
  await inputIsNow(true);
  await page.locator('.gallery-card').click(); // another input
  await inputIsNow(false);
  await dragOutputTo('#leftPane .pane-header'); // the whole pane takes the drop
  await inputIsNow(true);
  await page.locator('#compareModeBtn').click(); // the divider lies over the middle of the picture now
  await page.locator('.gallery-card').dragTo(page.locator('#divider'));
  await inputIsNow(false);
}));

test('an output that becomes the input while its download still loads stays greyed there', () => {
  let loads = 0;
  return withPage(() => null, async page => {
    await page.route('**/files/last-result?*require_revision*', async route => {
      loads += 1;
      if (loads === 1) await new Promise(resolve => setTimeout(resolve, 600)); // the download; reusing it is faster
      await route.fallback();
    });
    await page.locator('[data-save-image="rightContent"]').click();
    await page.locator('[data-use-image="rightContent"]').click();
    await page.waitForFunction(() => document.querySelector('#imgLeftContent img.preview')?.src.startsWith('blob:'));
    assert.equal(await page.locator('[data-save-image="imgLeftContent"]').isDisabled(), true);
    await page.waitForEvent('download');
    assert.equal(await page.locator('[data-save-image="imgLeftContent"]').isDisabled(), true);
  });
});

test('a replaced result is not saved or reused under its old name', () => withPage(url => (
  url.pathname === '/files/last-result' && url.searchParams.has('require_revision')
    ? { status: 409, json: { ok: false, error: 'The result image changed. Refresh the page.' } } : null
), async page => {
  await page.locator('[data-save-image="rightContent"]').click();
  await page.locator('#status').filter({ hasText: 'The result image changed' }).waitFor();
  assert.equal(await page.locator('[data-save-image="rightContent"]').isEnabled(), true);
}));

test('hovering a gallery card shows the whole image, without captions in the column', () => withPage(() => null, async page => {
  const card = page.locator('.gallery-card');
  await card.locator('img').waitFor();
  assert.equal((await card.innerText()).trim(), '');
  await card.hover();
  const popout = page.locator('#galleryPopout');
  await popout.waitFor();
  const { width, height } = await popout.locator('img').boundingBox();
  assert.equal(Math.round(height / width), 2); // the thumbnail's own shape, not the cropped card
  await card.click();
  await popout.waitFor({ state: 'hidden' });
}));

test('every run sends the ControlNet switch and the settings of the other workflows', async () => {
  const forms = [];
  await withPage((url, request) => {
    if (url.pathname !== '/api/generate') return null;
    forms.push(request.postData());
    return { json: { ok: true, last_result_url: `/files/last-result?t=${forms.length + 1}`, settings_summary: { positive_prompt: 'cat', loras: [] } } };
  }, async page => {
    const run = async () => {
      const shown = await page.locator('#rightContent').getAttribute('data-preview-url');
      await page.locator('#generateBtn').click();
      await page.waitForFunction(old => document.getElementById('rightContent').dataset.previewUrl !== old, shown);
    };
    await page.locator('[data-tab="upscale"]').click();
    await page.locator('#upscaleTargetWidthInput').fill('3072');
    await page.locator('[data-tab="img2img"]').click();
    await run();
    await page.locator('#controlnetEnabledInput').uncheck();
    await run();
    assert.equal(await page.locator('[data-save-image="rightContent"]').isEnabled(), true);
  });
  const field = (body, name) => body.match(new RegExp(`name="${name}"\\r\\n\\r\\n([^\\r]*)`))?.[1];
  assert.deepEqual(forms.map(body => field(body, 'controlnet_enabled')), ['true', 'false']);
  const workflow = JSON.parse(field(forms[0], 'workflow_settings_json'));
  assert.deepEqual(Object.keys(workflow).sort(), ['multi_sampler', 'tiled', 'upscale']);
  assert.equal(Number(workflow.upscale.target_width), 3072);
});

test('settings A1111 did not take stay marked as changed', async () => {
  const schema = ['alpha', 'beta'].map(key => ({ key, label: key, type: 'str', section: 'Section', category: 'Main' }));
  await withPage((url, request) => {
    if (url.pathname !== '/api/a1111-settings') return null;
    if (request.method() === 'GET') return { json: { ok: true, options: { alpha: 'a', beta: 'b' }, schema, errors: {} } };
    return { status: 502, json: { ok: false, error: 'A1111 rejected beta', options: { alpha: 'new a', beta: 'b' }, schema, errors: {}, changed: ['alpha'], failed: ['beta'] } };
  }, async page => {
    await page.locator('[data-tab="settings"]').click();
    await page.locator('#settingsContent .settings-control').first().waitFor();
    const controls = page.locator('#settingsContent .settings-control');
    await controls.nth(0).fill('new a');
    await controls.nth(1).fill('new b');
    page.on('dialog', dialog => dialog.accept());
    await page.locator('#settingsApplyBtn').click();
    await page.locator('#settingsStatus').filter({ hasText: 'A1111 rejected beta' }).waitFor();
    assert.deepEqual([await controls.nth(0).inputValue(), await controls.nth(1).inputValue()], ['new a', 'new b']);
    assert.match(await page.locator('#settingsDirtyCount').innerText(), /^1 /);
  });
});

test('every control of every tab can be reached in a small window', () => withPage(url => (
  url.pathname === '/api/options' ? { json: { ok: true, errors: {}, loras: Array.from({ length: 12 }, (_, index) => ({ name: `lora_${index}` })) } }
    : url.pathname === '/api/video/options' ? { json: { ok: true, models: VIDEO_MODELS } }
      : url.pathname === '/api/video/status' ? { json: { ok: true, jobs: [], engine_running: false, loaded_model: null, available_memory_gb: 58 } }
        : url.pathname === '/api/video/history' ? { json: { ok: true, videos: [] } } : null
), async page => {
  await page.setViewportSize({ width: 1200, height: 560 });
  await page.evaluate(() => document.querySelectorAll('details').forEach(details => { details.open = true; }));
  const tabs = await page.locator('[data-tab]').evaluateAll(buttons => buttons.map(button => button.dataset.tab));
  assert.ok(tabs.includes('model-merge'));
  const allReachable = async where => {
    const unreachable = await page.evaluate(async () => {
      // Size observers place the canvas margin fields a frame after the tab is shown.
      for (let frame = 0; frame < 3; frame += 1) await new Promise(requestAnimationFrame);
      const controls = [...document.querySelectorAll('.tab-panel.active :is(button, input, select, textarea, pre), .sidebar :is(button, input, select)')];
      return controls.filter(control => control.getClientRects().length && !control.closest('.gallery-scroll, .lora-rail')).filter(control => {
        control.scrollIntoView({ block: 'nearest', inline: 'nearest' });
        const box = control.getBoundingClientRect();
        const x = box.left + box.width / 2;
        const y = Math.min(box.top + box.height / 2, innerHeight - 8);
        const hit = document.elementFromPoint(x, y);
        return !hit || !(control.contains(hit) || hit.contains(control));
      }).map(control => control.id || control.title || control.outerHTML.slice(0, 80));
    });
    assert.deepEqual(unreachable, [], where);
  };
  for (const tab of tabs) {
    await page.locator(`[data-tab="${tab}"]`).click();
    await allReachable(tab);
  }
  await page.locator('[data-tab="img2vid"]').click();
  await page.locator('#videoModelInput').selectOption('ltx-2.5'); // the model with the most settings
  await allReachable('img2vid, every setting');
  await page.setViewportSize({ width: 1000, height: 800 });
  await page.locator('[data-tab="prompts"]').click();
  await allReachable('prompts, stacked layout');
  // Compare mode lays the panes over each other; each header keeps to its side of the divider.
  await page.locator('[data-tab="img2img"]').click();
  await page.locator('#compareModeBtn').click();
  for (const width of [1920, 1280, 1000]) {
    await page.setViewportSize({ width, height: 900 });
    await allReachable(`compare mode at ${width}px`);
  }
}));
