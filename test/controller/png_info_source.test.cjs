// Run with node --test, Playwright and Chromium. All controller requests are intercepted.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const { chromium } = require('playwright');

test('PNG Info uses the inspected original even after another tab replaces the shared input', async () => {
  const html = fs.readFileSync(path.join(__dirname, '../../controller/templates/index.html'), 'utf8');
  const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aZhoAAAAASUVORK5CYII=', 'base64');
  const inspected = Buffer.concat([png, Buffer.from('original source')]);
  let cached = inspected;
  const submitted = [];
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    await page.route('http://controller.test/**', route => {
      const req = route.request();
      const url = new URL(req.url());
      if (url.pathname === '/') return route.fulfill({ contentType: 'text/html', body: html });
      if (url.pathname === '/api/status') return route.fulfill({ json: {
        ok: true, synced: true, last_input_original_url: '/files/last-input-original?t=A',
        last_input_url: '/files/last-input?t=A', presets: [], settings_summary: {},
      } });
      if (url.pathname === '/files/last-input-original') {
        if (url.searchParams.has('require_revision') && (url.searchParams.get('t') !== 'A' || cached !== inspected)) {
          return route.fulfill({ status: 409, json: { ok: false, error: 'The cached input changed; select the image again' } });
        }
        return route.fulfill({ contentType: 'image/png', body: cached });
      }
      if (['/api/png-info', '/api/load-settings-from-png', '/api/create-preset-from-png'].includes(url.pathname)) {
        submitted.push([url.pathname, req.postDataBuffer()?.includes(inspected) ?? false]);
        return route.fulfill({ json: { ok: true, source_label: 'source.png', settings_summary: { model: 'fixture' }, presets: [] } });
      }
      return route.fulfill({ json: { ok: true, items: [], results: [], options: {}, errors: {} } });
    });
    await page.goto('http://controller.test/');
    await page.locator('[data-tab="png-info"]').click();
    await page.locator('#pngInfoInspectBtn').click();
    await page.locator('#pngInfoStatus').filter({ hasText: /Loaded PNG info/ }).waitFor();
    cached = Buffer.concat([png, Buffer.from('replacement source')]);
    await page.locator('#pngInfoLoadBtn').click();
    await page.locator('#pngInfoStatus').filter({ hasText: /Loaded settings from PNG/ }).waitFor();
    page.once('dialog', dialog => dialog.accept('test preset'));
    await page.locator('#pngInfoPresetBtn').click();
    await page.locator('#pngInfoStatus').filter({ hasText: /Created preset/ }).waitFor();
    assert.deepEqual(submitted, [
      ['/api/png-info', true], ['/api/load-settings-from-png', true], ['/api/create-preset-from-png', true],
    ]);

    await page.locator('#pngInfoInspectBtn').click();
    await page.locator('#pngInfoStatus').filter({ hasText: /cached input changed/ }).waitFor();
    assert.equal(await page.locator('#pngInfoLoadBtn').isDisabled(), true);
    assert.equal(await page.locator('#pngInfoPresetBtn').isDisabled(), true);
  } finally {
    await browser.close();
  }
});
