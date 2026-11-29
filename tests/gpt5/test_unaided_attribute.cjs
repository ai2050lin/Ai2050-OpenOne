const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const folder = path.resolve(process.argv[2]);
  const data = JSON.parse(await fs.readFile(path.join(folder, 'view-check.json'), 'utf8'));
  const url = pathToFileURL(path.join(folder, data.page)).href;
  process.env.TEMP = process.env.TMP = path.join(folder, 'browser-tmp');
  await fs.mkdir(process.env.TEMP, {recursive: true});
  const browser = await chromium.launch({headless: true, executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-background-networking']});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(String(error)));
    let limits;
    for (const sample of data.examples) {
      await page.goto(url + '#' + encodeURIComponent(sample.id));
      await page.waitForFunction(id => document.querySelector('#fig').dataset.ready === id, sample.id);
      assert.equal(await page.locator('#item option').count(), data.n);
      assert.deepEqual(JSON.parse(await page.locator('#records').textContent()).record, sample.raw);
      const plot = await page.locator('#fig').evaluate(fig => {
        const trace = fig.data[0];
        return {points: trace.z.length, limits: [trace.marker.cmin, trace.marker.cmax]};
      });
      assert.equal(plot.points, 22);
      if (limits) assert.deepEqual(plot.limits, limits);
      limits = plot.limits;
      await page.locator('#fig').evaluate((fig, i) => fig.emit('plotly_click', {points: [{pointNumber: i}]}), sample.index);
      assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()), sample.point);
    }
    await page.fill('#search', data.examples[0].name);
    assert.ok(await page.locator('#item option').count() >= 4);
    await page.fill('#search', 'zz-no-record-matches');
    await page.waitForFunction(() => document.querySelector('#fig').dataset.ready === 'empty');
    assert.equal(await page.locator('#raw').textContent(), '无');
    assert.deepEqual(errors, []);
    const receipt = {cases: data.n, checked: data.examples.map(s => s.id), limits, errors, empty: true};
    await fs.writeFile(path.join(folder, 'browser.json'), JSON.stringify(receipt));
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
