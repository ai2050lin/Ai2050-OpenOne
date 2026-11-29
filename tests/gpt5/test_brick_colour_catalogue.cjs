const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const dir = path.resolve(process.argv[2]);
  const cases = (await fs.readFile(path.join(dir, 'case_results.jsonl'), 'utf8')).trim().split('\n').map(s => JSON.parse(s));
  const sample = JSON.parse(await fs.readFile(path.join(dir, 'view-check.json'), 'utf8'));
  process.env.TMP = process.env.TEMP = path.join(dir, 'browser-tmp');
  await fs.mkdir(process.env.TEMP, {recursive: true});
  const browser = await chromium.launch({headless: true, executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-background-networking']});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(String(e)));
    const url = pathToFileURL(path.join(dir, sample.page)).href;
    await page.goto(url + '#3001');
    await page.waitForFunction(() => document.querySelector('#fig').dataset.ready === '3001');
    assert.equal(await page.locator('#item option').count(), 9);
    const points = [];
    for (const row of cases) {
      await page.goto(url + '#' + encodeURIComponent(row.case_id));
      await page.waitForFunction(id => document.querySelector('#fig').dataset.ready === id, row.case_id);
      assert.deepEqual(JSON.parse(await page.locator('#records').textContent()).record, row);
      assert.match(await page.locator('#description').textContent(), /模型原值无/);
      for (const [i, item] of row.manufacturer_same_number.entries()) {
        await page.locator('#fig').evaluate((fig, n) => fig.emit('plotly_click', {points: [{pointNumber: n}]}), i);
        const point = JSON.parse(await page.locator('#raw').textContent());
        assert.equal(point[2], item.quantity);
        assert.ok(point[3].includes(item.colour) && point[3].includes(item.element));
        points.push(item.element);
      }
      if (!row.manufacturer_same_number.length) assert.match(await page.locator('#fig').textContent(), /无同号商品卡/);
    }
    for (const element of ['300121', '300123']) {
      await page.fill('#search', element);
      await page.waitForFunction(() => document.querySelector('#fig').dataset.ready === '3001');
      assert.equal(await page.locator('#item option').count(), 1);
    }
    await page.fill('#search', 'no-such-part-xyz');
    await page.waitForFunction(() => document.querySelector('#fig').dataset.ready === 'empty');
    assert.equal(await page.locator('#raw').textContent(), '无');
    assert.deepEqual(errors, []);
    await fs.writeFile(path.join(dir, 'browser.json'), JSON.stringify({cases: cases.length, elements: points, empty: true, errors}));
  } finally { await browser.close(); }
}
main().catch(e => {console.error(e);process.exitCode = 1;});
