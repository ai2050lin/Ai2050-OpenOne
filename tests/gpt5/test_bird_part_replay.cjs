const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

(async () => {
  const folder = path.resolve(process.argv[2]);
  const validation = JSON.parse(await fs.readFile(path.join(folder, 'validation.json'), 'utf8'));
  process.env.TEMP = path.join(folder, 'browser-tmp');
  process.env.TMP = process.env.TEMP;
  await fs.mkdir(process.env.TEMP, {recursive:true});
  const browser = await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(String(e)));
    await page.goto(pathToFileURL(path.join(folder, '鸟种与部位-逐图3D.html')).href + '#' + validation.counter);
    await page.waitForFunction(id => document.querySelector('#fig').dataset.photo === String(id), validation.counter);
    assert.ok((await page.locator('#ref').textContent()).includes(validation.source));
    const raw = await page.evaluate(k => {
      const fig=document.querySelector('#fig');
      fig.emit('plotly_click',{points:[{customdata:k}]});
      return Number(document.querySelector('#value').dataset.code);
    }, validation.attribute);
    assert.equal(raw, validation.code);
    assert.ok((await page.locator('#value').textContent()).includes(validation.visible ? '部位可见' : '部位不可见'));
    await page.fill('#photo','1');
    await page.locator('#photo').press('Tab');
    await page.waitForFunction(() => document.querySelector('#fig').dataset.photo === '1');
    assert.equal(await page.locator('#bird option').count(),200);
    await page.fill('#find','Fratercula corniculata');
    await page.locator('#find').press('Tab');
    await page.waitForFunction(() => document.querySelector('#ref').textContent.includes('Horned Puffin'));
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(folder,'browser-check.json'),JSON.stringify({errors,photo:validation.counter,raw,source:validation.source,returned_to_first:true}));
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
