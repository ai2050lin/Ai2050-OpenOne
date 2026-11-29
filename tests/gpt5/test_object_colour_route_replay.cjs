const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const dir = path.resolve(process.argv[2]);
  const audit = JSON.parse(await fs.readFile(path.join(dir, 'view-check.json'), 'utf8'));
  process.env.TMP = process.env.TEMP = path.join(dir, 'browser-tmp');
  await fs.mkdir(process.env.TEMP, {recursive:true});
  const browser = await chromium.launch({headless:true,
    executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const page = await browser.newPage();
    const checked = [], errors = [];
    page.on('pageerror', e => errors.push(e.message));
    for (const row of audit.items) {
      const url = pathToFileURL(path.join(dir, audit.page));
      url.hash = encodeURIComponent(row.id);
      await page.goto(url.href);
      for (const mode of audit.field_range ? ['votes','tokens','field'] : ['votes','tokens']) {
        await page.selectOption('#mode', mode);
        await page.waitForFunction(key=>document.querySelector('#fig').dataset.ready===key, row.id+'|'+mode);
        assert.deepEqual(JSON.parse(await page.locator('#source').textContent()), row.source);
        assert.equal(await page.locator('#native').textContent(), row.missing);
        const expected = row[mode];
        const got = await page.locator('#fig').evaluate((fig, i)=>{
          fig.emit('plotly_click', {points:[{pointNumber:i}]});
          return [fig.data[0].z[i], fig.data[0].z.length, fig.layout.scene.zaxis.range];
        }, expected.index);
        const range = mode==='votes' ? audit.range : mode==='field' ? audit.field_range : [0,151935];
        assert.deepEqual(got, [expected.value.z, expected.count, range]);
        assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()), expected.value);
      }
      await page.fill('#search', row.alias);
      assert.ok(await page.locator('#items option').count() >= 2);
      checked.push(row.id);
    }
    await page.fill('#search','ai2050-no-b20-route-case');
    await page.waitForFunction(()=>document.querySelector('#fig').dataset.ready==='empty');
    assert.equal(await page.locator('#raw').textContent(), '无');
    assert.deepEqual(errors, []);
    await fs.writeFile(path.join(dir,'browser.json'), JSON.stringify({items:audit.n, checked, empty:true, errors}));
  } finally {
    await browser.close();
  }
}

main().catch(e=>{console.error(e);process.exitCode=1;});
