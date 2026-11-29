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
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']
  });
  try {
    const page = await browser.newPage();
    const errors = [];
    const checked = [];
    page.on('pageerror', error => {
      errors.push(String(error));
      console.error(error.stack || error.message);
    });
    const base = pathToFileURL(path.join(folder, expected.page)).href;
    for (const row of expected.rows) {
      await page.goto(base + '#' + encodeURIComponent(row.id));
      await page.waitForFunction(id => document.querySelector('#figure').dataset.ready === id, row.id);
      assert.equal(await page.locator('#items option').count(), expected.n);
      assert.equal(await page.locator('#native').textContent(), row.missing);
      const source = JSON.parse(await page.locator('#source').textContent());
      assert.deepEqual(source, row.source);
      const checkedPoints = await page.locator('#figure').evaluate((fig, index) => {
        if (index === null) return [];
        fig.emit('plotly_click', {points:[{pointNumber:index}]});
        return [fig.data[0].z[index], fig.data[0].z.length, fig.layout.scene.zaxis.range];
      }, row.index);
      if (row.index === null) {
        assert.match(await page.locator('#figure').textContent(), /^无/);
        assert.equal(await page.locator('#raw').textContent(), '无');
      } else {
        assert.deepEqual(checkedPoints, [row.point.id, row.count, [0, 151935]]);
        assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()), row.point);
      }
      await page.fill('#search', row.source.name);
      assert.ok(await page.locator('#items option').count() >= 1);
      checked.push(row.id);
    }
    await page.fill('#search', 'no-such-object-ai2050');
    await page.waitForFunction(() => document.querySelector('#figure').dataset.ready === 'empty');
    assert.equal(await page.locator('#raw').textContent(), '无');
    assert.deepEqual(errors, []);
    await fs.writeFile(path.join(folder, 'browser.json'), JSON.stringify({cases:expected.n,checked,empty:true,errors}));
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
