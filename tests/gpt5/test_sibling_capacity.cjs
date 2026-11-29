const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const folder = path.resolve(process.argv[2]);
  const expected = JSON.parse(await fs.readFile(path.join(folder, 'view-check.json'), 'utf8'));
  process.env.TMP = process.env.TEMP = path.join(folder, 'browser-tmp');
  await fs.mkdir(process.env.TEMP, {recursive:true});
  const browser = await chromium.launch({
    headless:true, executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-background-networking']
  });
  try {
    const page = await browser.newPage();
    const errors = [], checked = [];
    page.on('pageerror', error => errors.push(String(error)));
    const base = pathToFileURL(path.join(folder, expected.page)).href;
    for (const [index, item] of expected.panels.entries()) {
      await page.goto(base + '#' + encodeURIComponent(item.id));
      await page.waitForFunction(id => document.querySelector('#fig').dataset.ready === id, item.id);
      assert.equal(await page.locator('#item option').count(), expected.n);
      assert.equal(await page.locator('#description').textContent(), item.text);
      const records = JSON.parse(await page.locator('#records').textContent());
      assert.deepEqual(records.find(row => row.id === item.id), item.source);
      assert.equal(records.length, 4);
      if (index === 0) assert.equal(item.source.completion, null);
      else assert.ok(item.source.completion.ids.length > 1);
      const scale = await page.locator('#fig').evaluate(fig => {
        fig.emit('plotly_click', {points:[{pointNumber:0}]});
        const trace = fig.data[0];
        return [trace.marker.cmin, trace.marker.cmax, trace.z.length];
      });
      assert.deepEqual(scale, [0, 1, 44]);
      assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()), item.raw);
      await page.fill('#search', item.source.name);
      assert.ok(await page.locator('#item option').count() >= 2);
      await page.fill('#search', '');
      checked.push(item.id);
    }
    await page.fill('#search', 'zz-no-such-colour-entity');
    await page.waitForFunction(() => document.querySelector('#fig').dataset.ready === 'empty');
    assert.equal(await page.locator('#raw').textContent(), '无');
    assert.deepEqual(errors, []);
    await fs.writeFile(path.join(folder, 'browser.json'), JSON.stringify({
      cases:expected.n, checked, markersPerCase:44, fixedScale:[0,1], empty:true, errors
    }));
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode=1; });
