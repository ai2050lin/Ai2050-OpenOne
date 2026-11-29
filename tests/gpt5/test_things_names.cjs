const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function verify(dir) {
  const read = name => fs.readFile(path.join(dir, name), 'utf8');
  const source = (await read('case_results.jsonl')).trim().split(/\r?\n/).map(JSON.parse);
  const meta = JSON.parse(await read('view-check.json'));
  const old = meta.checks.find(row => row.name === 'baseball_glove');
  const noRun = source.find(row => row.old_cases.length === 0);
  process.env.TEMP = process.env.TMP = path.join(dir, 'browser-tmp');
  await fs.mkdir(process.env.TMP, {recursive:true});
  const browser = await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const page = await browser.newPage(), errors = [];
    page.on('pageerror', error => errors.push(String(error)));
    await page.goto(pathToFileURL(path.join(dir,'物品原值-3D.html')).href);
    assert.deepEqual(await page.evaluate(() => rows), source);
    assert.equal(await page.locator('#item option').count(), source.length);
    await page.fill('#q','baseball mitt');
    assert.equal(await page.locator('#item option').count(),1);
    assert.match(await page.locator('#info').textContent(),/139 次[\s\S]*76 次/);
    await page.selectOption('#case', old.id);
    const child = await (await page.$('#show')).contentFrame();
    await child.waitForFunction(id => document.querySelector('#graph')?.dataset.ready === id, old.id);
    await child.selectOption('#field', old.field);
    await child.waitForFunction(row => {
      const el = document.querySelector('#graph');
      return el.dataset.ready === row.id && el.data?.[0]?.z[row.pos] === row.value;
    }, old);
    await child.locator('#graph').evaluate((el, pos) => el.emit('plotly_click',{points:[{pointNumber:pos}]}), old.pos);
    const got = JSON.parse(await child.locator('#value').textContent());
    const {case_id,site,token,field,coord,value} = old;
    assert.deepEqual(got, {case_id,site,token,field,coord,value});
    await page.fill('#q', noRun.case_id);
    assert.equal(await page.locator('#show').isVisible(), false);
    assert.match(await page.locator('#state').textContent(),/无/);
    await page.fill('#q','unknown-no-such-concept');
    assert.equal(await page.locator('#info').textContent(),'无');
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({materials:source.length,parent_cases:meta.parents,
      prior_names:meta.checks.length,click:got,empty:true,missing:true,errors}));
  } finally {
    await browser.close();
  }
}
verify(path.resolve(process.argv[2])).catch(error=>{console.error(error);process.exitCode=1;});
