const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const { pathToFileURL } = require('node:url');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function check() {
  const folder = path.resolve(process.argv[2]);
  const spec = JSON.parse(await fs.readFile(path.join(folder, 'view-check.json'), 'utf8'));
  process.env.TMP = process.env.TEMP = path.join(folder, 'browser-tmp');
  await fs.mkdir(process.env.TEMP, { recursive: true });
  const browser = await chromium.launch({ headless: true, executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-background-networking'] });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(String(error)));
    const url = pathToFileURL(path.join(folder, spec.page)).href;
    await page.goto(url + '#' + encodeURIComponent(spec.id));
    await page.waitForFunction(id => document.querySelector('#fig').dataset.ready === id, spec.id);
    assert.equal(await page.locator('#item option').count(), spec.n);
    for (const [mode, raw] of Object.entries({points:spec.raw,...spec.modes})) {
      await page.selectOption('#metric',mode);
      await page.waitForFunction(raw => document.querySelector('#fig').data?.[0]?.text[0] === raw[3],raw);
      await page.locator('#fig').evaluate(fig => fig.emit('plotly_click', {points:[{pointNumber:0}]}));
      assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()), raw);
    }
    if (spec.unopened) {
      await page.evaluate(id => {location.hash = encodeURIComponent(id)}, spec.unopened);
      await page.waitForFunction(id => document.querySelector('#fig').dataset.ready === id, spec.unopened);
      assert.match(await page.locator('#description').textContent(), /未开封/);
    }
    await page.fill('#search', 'zero-match-xyz');
    await page.waitForFunction(() => document.querySelector('#fig').dataset.ready === 'empty');
    assert.equal(await page.locator('#raw').textContent(), '无');
    assert.deepEqual(errors, []);
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({errors, n:spec.n,example:spec.id, testedModes:4, empty:true, unopened:spec.unopened}));
  } finally { await browser.close(); }
}
check().catch(error => { console.error(error); process.exitCode=1; });
