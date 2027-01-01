// Run with node --test, Playwright and Chromium. All controller requests are intercepted.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const { chromium } = require('playwright');

const html = fs.readFileSync(path.join(__dirname, '../../controller/templates/index.html'), 'utf8');
const picture = (width, height) => `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><rect width="100%" height="100%"/></svg>`;
const MODELS = require('./video_models.cjs');
const JOB = { id: '0123456789abcdef', state: 'running', phase: 'Drawing the video', step: 3, steps: 8, seconds: 95, error: null, url: null, cancel_requested: false,
  settings: { model: 'minimax-h3', width: 1024, height: 1024, seconds: 5 } };
const VIDEO = { url: '/files/video/2026-12-29/00000-5-minimax-h3.mp4', name: '00000-5-minimax-h3.mp4',
  settings: { model: 'ltx-2.5', mode: 'standard', prompt: 'old prompt', sound: 'wind', negative_prompt: 'grain', width: 640, height: 576, seconds: 8, fps: 48, steps: 11, seed: 5, guidance: 2, image_strength: 0.5, keep_sound: false, frames: 385 } };

// Opens the page on fixture responses with the img2vid tab chosen. `server` holds what the video routes answer.
async function withTab(server, run) {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1400, height: 900 }, acceptDownloads: true });
    const pageErrors = [];
    page.on('pageerror', err => pageErrors.push(String(err)));
    const sent = [];
    await page.route('http://controller.test/**', route => {
      const request = route.request();
      const url = new URL(request.url());
      if (request.method() === 'POST') sent.push({ path: url.pathname, body: request.postData() || '' });
      if (url.pathname === '/') return route.fulfill({ contentType: 'text/html', body: html });
      if (url.pathname === '/api/status') return route.fulfill({ json: { ok: true, synced: true, presets: [], settings_summary: { prompt: 'a cat, <lora:x:1>, window', loras: [] },
        last_input_original_url: '/files/last-input-original?t=A', last_input_url: '/files/last-input?t=A' } });
      if (url.pathname === '/api/video/options') return server.options ? route.fulfill(server.options) : route.fulfill({ json: { ok: true, models: MODELS } });
      if (url.pathname === '/api/video/status') return route.fulfill({ json: { ok: true, jobs: server.jobs || [], engine_running: true, loaded_model: null, available_memory_gb: 58.2 } });
      if (url.pathname === '/api/video/history') {
        const videos = server.videos || [];
        return route.fulfill({ json: { ok: true, videos: videos.slice(0, Number(url.searchParams.get('limit'))), total: videos.length, bytes: videos.length * 3 * 1024 * 1024 } });
      }
      if (url.pathname === '/api/video/delete') {
        if (server.refuse) return route.fulfill({ status: 500, json: { ok: false, error: server.refuse } });
        server.videos = server.videos.filter(video => video.url !== JSON.parse(request.postData()).url);
        return route.fulfill({ json: { ok: true } });
      }
      if (url.pathname === '/api/video/generate') { server.jobs = [JOB]; return route.fulfill({ json: { ok: true, job: JOB } }); }
      if (url.pathname === '/api/video/cancel') { server.jobs = [{ ...JOB, state: 'cancelled' }]; return route.fulfill({ json: { ok: true, job: server.jobs[0] } }); }
      if (url.pathname.startsWith('/files/video/')) return route.fulfill({ contentType: 'video/mp4', body: 'clip', headers: { 'Content-Disposition': `inline; filename=${path.basename(url.pathname)}` } });
      if (url.pathname.startsWith('/files/')) return route.fulfill({ contentType: 'image/svg+xml', body: picture(1600, 900) });
      return route.fulfill({ json: { ok: true, items: [], results: [], options: {}, errors: {} } });
    });
    await page.goto('http://controller.test/');
    await page.locator('#imgLeftContent img.preview').waitFor();
    await page.locator('[data-tab="img2vid"]').click();
    if (!server.options) await page.waitForFunction(() => document.querySelectorAll('#videoModelInput option').length === 2 && document.getElementById('videoWidthInput').value);
    await run(page, sent);
    assert.deepEqual(pageErrors, []);
  } finally {
    await browser.close();
  }
}
const values = page => page.evaluate(() => Object.fromEntries(['Model', 'Mode', 'Seconds', 'Width', 'Height', 'Steps', 'Fps', 'Strength', 'Guidance', 'Seed', 'Prompt', 'Sound', 'Negative'].map(name => [name, document.getElementById(`video${name}Input`).value])));

test('each model shows its own settings and the size follows the picture', () => withTab({}, async page => {
  assert.equal(await page.locator('#videoNegativeLabel').isVisible(), false); // H3 has no negative prompt
  assert.equal(await page.locator('#videoGuidanceRow').isVisible(), false);
  assert.equal(await page.locator('#modelSelect').isVisible().catch(() => false), false);
  let now = await values(page);
  assert.deepEqual([now.Width, now.Height, now.Steps], ['1376', '768', '8']);
  await page.locator('#videoModeInput').selectOption('best');
  assert.equal((await values(page)).Steps, '20');
  await page.locator('#videoSmallFirstInput').check();

  await page.locator('#videoModelInput').selectOption('ltx-2.5');
  now = await values(page);
  assert.deepEqual([now.Negative, now.Guidance, now.Strength], ['blurry', '1', '0.7']);
  assert.equal(Number(now.Width) % 64 + Number(now.Height) % 64, 0);
  assert.equal(await page.locator('#videoNegativeLabel').isVisible(), true);
  assert.equal(await page.locator('#videoStepsRow').isVisible(), false);
  assert.equal(await page.locator('#videoSparseRow').isVisible(), false);
  assert.equal(await page.locator('#videoEasycacheRow').isVisible(), false);
  assert.equal(await page.locator('#videoSmallFirstRow').isVisible(), false);

  await page.locator('#videoModelInput').selectOption('minimax-h3'); // its choices came back
  now = await values(page);
  assert.deepEqual([now.Mode, now.Steps, await page.locator('#videoSmallFirstInput').isChecked(), await page.locator('#videoSparseInput').isChecked()], ['best', '20', true, false]);

  await page.locator('[data-tab="img2img"]').click();
  assert.equal(await page.locator('#videoSettings').isVisible(), false);
  assert.equal(await page.locator('#stepsInput').isVisible(), true);
}));

test('a video is sent with its own prompt, shows its progress and can be cancelled', () => withTab({}, async (page, sent) => {
  const generate = page.locator('#generateBtn');
  assert.equal(await generate.textContent(), 'Generate video');
  assert.equal(await generate.isDisabled(), true); // no prompt yet
  await page.locator('#videoCopyPromptBtn').click();
  assert.equal((await values(page)).Prompt, 'a cat, window');
  await page.locator('#videoPromptInput').fill('The cat yawns');
  await page.locator('#videoSoundInput').fill('a yawn');
  await page.locator('#videoSparseInput').check();
  await page.locator('#videoEasycacheInput').check();
  await page.locator('#videoSmallFirstInput').check();
  await page.locator('#videoEndFileInput').setInputFiles({ name: 'end.svg', mimeType: 'image/svg+xml', buffer: Buffer.from(picture(10, 10)) });
  await generate.click();
  await page.locator('.video-job', { hasText: 'step 3 of 8 · 1 min 35 s' }).waitFor();
  const { body } = sent.find(item => item.path === '/api/video/generate');
  const settings = JSON.parse(body.match(/name="settings"\r\n\r\n(.*)\r\n/)[1]);
  assert.deepEqual(settings, { model: 'minimax-h3', mode: 'fast', prompt: 'The cat yawns', sound: 'a yawn', width: 1376, height: 768, seconds: 5, fps: 24, steps: 6, seed: -1, keep_sound: true, sparse: true, easycache: true, small_first: true });
  assert.match(body, /name="input_revision"\r\n\r\nA/);
  assert.match(body, /name="end_image"; filename="end.svg"/);
  assert.equal(sent.some(item => ['/api/txt2img', '/api/generate'].includes(item.path)), false);
  assert.equal(await generate.isEnabled(), true); // another one can be queued

  await page.locator('[data-cancel]').click();
  await page.locator('.video-job').waitFor({ state: 'detached' });
  assert.deepEqual(JSON.parse(sent.find(item => item.path === '/api/video/cancel').body), { id: JOB.id });
}));

test('a finished video plays, can be saved and gives its settings back', () => {
  const server = { jobs: [JOB] };
  return withTab(server, async page => {
    await page.locator('.video-job').waitFor();
    server.videos = [VIDEO];
    server.jobs = [{ ...JOB, state: 'done', url: VIDEO.url }];
    await page.locator('#videoContent video').waitFor();
    assert.equal(await page.locator('#videoContent video').getAttribute('src'), VIDEO.url);
    assert.equal(await page.locator('.video-card.active').count(), 1);
    await page.locator('#videoSettingsBtn').click();
    const now = await values(page);
    assert.deepEqual([now.Model, now.Prompt, now.Negative, now.Width, now.Height, now.Seconds, now.Fps, now.Guidance, now.Seed], ['ltx-2.5', 'old prompt', 'grain', '640', '576', '8', '48', '2', '5']);
    const save = page.locator('[data-save-image="videoContent"]');
    const [download] = await Promise.all([page.waitForEvent('download'), save.click()]);
    assert.equal(download.suggestedFilename(), VIDEO.name);
    await page.waitForFunction(() => document.querySelector('[data-save-image="videoContent"]').disabled);
  });
});

test('a failed video says why, and a stopped A1111 is explained', async () => {
  const server = { jobs: [JOB] };
  await withTab(server, async page => {
    await page.locator('.video-job').waitFor();
    server.jobs = [{ ...JOB, state: 'failed', error: 'Not enough free memory' }];
    await page.locator('.video-job.failed', { hasText: 'Not enough free memory' }).waitFor();
    await page.locator('[data-dismiss]').click();
    assert.equal(await page.locator('.video-job').count(), 0);
  });
  const stopped = { options: { status: 503, json: { ok: false, error: 'A1111 is not running, or still starting' } } };
  await withTab(stopped, async page => {
    await page.locator('#status', { hasText: 'A1111 is not running, or still starting' }).waitFor();
    assert.equal(await page.locator('#generateBtn').isDisabled(), true);
    assert.match(await page.locator('#generateBtn').getAttribute('title'), /not running/);
    stopped.videos = [VIDEO];
    await page.locator('[data-tab="img2img"]').click();
    await page.locator('[data-tab="img2vid"]').click();
    await page.locator('.video-card').waitFor(); // finished videos are files and need no A1111
  });
});

test('a video plays only when it is chosen or finished in sight', () => {
  const server = { jobs: [JOB], videos: [VIDEO] };
  return withTab(server, async page => {
    const player = page.locator('#videoContent video');
    const playing = () => player.evaluate(video => video.dataset.playing === 'yes');
    await player.waitFor();
    assert.equal(await player.evaluate(video => video.paused), true); // the tab was only opened
    await page.evaluate(() => { // the fixture clip cannot really be played
      HTMLMediaElement.prototype.play = async function () { this.dataset.playing = 'yes'; };
      HTMLMediaElement.prototype.pause = function () { this.dataset.playing = 'no'; };
    });
    await page.locator('.video-open').click();
    assert.equal(await playing(), true);
    await page.locator('[data-tab="img2img"]').click();
    assert.equal(await playing(), false);
    const next = { ...VIDEO, url: VIDEO.url.replace('00000', '00001') };
    server.videos = [next, VIDEO];
    server.jobs = [{ ...JOB, state: 'done', url: next.url }];
    await page.waitForFunction(url => document.querySelector('#videoContent video').getAttribute('src') === url, next.url);
    assert.equal(await playing(), false);
  });
});

test('a video lost in a service restart is reported', () => {
  const server = { jobs: [JOB] };
  return withTab(server, async page => {
    await page.locator('.video-job').waitFor();
    server.jobs = [];
    await page.locator('#status', { hasText: 'restarted' }).waitFor();
    assert.equal(await page.locator('.video-job').count(), 0);
  });
});

test('the end picture can become the start picture, and a random seed replaces a bad one', () => withTab({}, async page => {
  await page.locator('#videoEndFileInput').setInputFiles({ name: 'end.svg', mimeType: 'image/svg+xml', buffer: Buffer.from(picture(300, 600)) });
  await page.locator('#videoEndContent img.preview').dragTo(page.locator('#videoInputContent img.preview'));
  await page.waitForFunction(() => document.querySelector('#videoInputContent img.preview')?.naturalWidth === 300);
  await page.locator('#videoPromptInput').fill('waves');
  await page.locator('#videoSeedInput').fill('1.5');
  assert.equal(await page.locator('#generateBtn').isDisabled(), true);
  await page.locator('#videoSeedRandomBtn').click();
  assert.equal(await page.locator('#generateBtn').isEnabled(), true);
}));

const videosNamed = (...numbers) => numbers.map(number => ({ ...VIDEO, url: VIDEO.url.replace('00000', number), name: VIDEO.name.replace('00000', number) }));

test('a finished video can be deleted, from the strip and from the player', () => {
  const server = { videos: videosNamed('00003', '00002', '00001') };
  return withTab(server, async (page, sent) => {
    const names = () => page.locator('.video-card').evaluateAll(cards => cards.map(card => card.dataset.url.match(/(\d{5})-/)[1]));
    const shown = () => page.locator('#videoContent video').getAttribute('src');
    const deleted = () => sent.filter(item => item.path === '/api/video/delete').map(item => JSON.parse(item.body).url.match(/(\d{5})-/)[1]);
    const questions = [];
    let answer = false;
    page.on('dialog', dialog => { questions.push(dialog.message()); return answer ? dialog.accept() : dialog.dismiss(); });
    await page.locator('#videoStorage', { hasText: '3 videos · 9.0 MB' }).waitFor();
    assert.match(await shown(), /00003/);

    await page.locator('.video-delete').nth(1).click(); // the question is answered with no
    assert.match(questions[0], /00002-5-minimax-h3\.mp4.*cannot be undone/);
    assert.deepEqual([deleted(), await names()], [[], ['00003', '00002', '00001']]);

    answer = true;
    await page.evaluate(() => { document.querySelectorAll('.video-card').forEach(card => { card.dataset.before = 'yes'; }); });
    await page.locator('.video-delete').nth(1).click();
    await page.locator('#videoStorage', { hasText: '2 videos' }).waitFor();
    assert.deepEqual([deleted(), await names()], [['00002'], ['00003', '00001']]);
    assert.match(await shown(), /00003/); // the one shown stays
    assert.equal(await page.locator('.video-card[data-before="yes"]').count(), 2); // and so do the other cards
    await page.waitForFunction(() => document.activeElement?.closest('.video-card')?.dataset.url.includes('00001'));

    await page.locator('#videoDeleteBtn').click(); // the one shown: the next one takes its place
    await page.waitForFunction(() => document.querySelector('#videoContent video')?.getAttribute('src').includes('00001'));
    assert.equal(await page.locator('.video-card.active').count(), 1);

    server.refuse = 'The video could not be deleted';
    await page.locator('#videoDeleteBtn').click();
    await page.locator('#status', { hasText: 'could not be deleted' }).waitFor();
    await page.waitForFunction(() => !document.getElementById('videoDeleteBtn').disabled);
    assert.match(await shown(), /00001/);

    server.refuse = null;
    await page.locator('#videoDeleteBtn').click();
    await page.locator('#videoContent', { hasText: 'No video yet' }).waitFor();
    assert.equal(await page.locator('#videoHistory').textContent(), 'No videos yet');
    assert.equal(await page.locator('#videoStorage').textContent(), '');
    for (const button of ['#videoDeleteBtn', '#videoFrameBtn', '#videoSettingsBtn', '[data-save-image="videoContent"]']) assert.equal(await page.locator(button).isDisabled(), true, button);

    server.videos = videosNamed('00001'); // a new video with the name of a deleted one
    server.jobs = [JOB];
    await page.locator('[data-tab="img2img"]').click();
    await page.locator('[data-tab="img2vid"]').click();
    await page.locator('.video-card.active').waitFor();
    assert.equal(await page.locator('#videoDeleteBtn').isEnabled(), true);
  });
});

test('older videos can be listed too', () => withTab({ videos: videosNamed(...Array.from({ length: 45 }, (_, index) => String(10045 - index))) }, async page => {
  await page.locator('#videoStorage', { hasText: '45 videos' }).waitFor();
  assert.equal(await page.locator('.video-card').count(), 40);
  await page.locator('#videoOlderBtn').click();
  await page.waitForFunction(() => document.querySelectorAll('.video-card').length === 45);
  assert.equal(await page.locator('#videoOlderBtn').isVisible(), false);
}));
