const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const { pathToFileURL } = require('node:url');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const folder = path.resolve(process.argv[2]);
  const read = async name => JSON.parse(await fs.readFile(path.join(folder,name),'utf8'));
  const spec = await read('view-check.json');
  const parent = path.resolve((await read('history.json')).sources.native.work);
  process.env.TMP = process.env.TEMP = path.join(folder, 'browser-tmp');
  await fs.mkdir(process.env.TEMP, {recursive:true});
  const browser = await chromium.launch({headless:true, executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror',error=>errors.push(String(error)));
    const ready = async (mode,id=spec.id) => page.waitForFunction(val=>document.querySelector('#fig').dataset.ready===val,id+'|'+mode);
    const point = async i => {
      await page.locator('#fig').evaluate((f,k)=>f.emit('plotly_click',{points:[{pointNumber:k}]}),i);
      return JSON.parse(await page.locator('#raw').textContent());
    };
    const scale = async () => page.locator('#fig').evaluate(f=>[f.data[0].marker.cmin,f.data[0].marker.cmax]);
    await page.goto(pathToFileURL(path.join(folder,spec.page)).href+'#'+encodeURIComponent(spec.id));
    await ready('margin');assert.equal(await page.locator('#item option').count(),196);
    assert.equal((await point(0)).value,spec.raw);
    const firstScale = await scale();
    const index = await page.locator('#item').evaluate(s=>s.selectedIndex===0?1:0);
    await page.selectOption('#item',{index});await ready('margin',decodeURIComponent(new URL(page.url()).hash.slice(1)));
    assert.deepEqual(await scale(),firstScale);
    await page.goto(pathToFileURL(path.join(folder,spec.page)).href+'#'+encodeURIComponent(spec.id));
    await ready('margin');await page.selectOption('#metric','pooled');await ready('pooled');
    assert.equal((await point(0)).value,spec.raw_pool);
    await page.selectOption('#metric','native');await ready('missing');assert.match(await page.locator('#fig').textContent(),/无/);
    await page.setInputFiles('#file',{name:spec.filename,mimeType:'application/octet-stream',buffer:Buffer.from('wrong bits')});
    await page.waitForFunction(()=>document.querySelector('#fig').textContent.includes('SHA-256'));
    await page.setInputFiles('#file',path.join(folder,spec.filename));await ready('native');
    assert.deepEqual(await scale(),[-spec.scale,spec.scale]);
    assert.deepEqual([(await point(0)).value,(await point(5119)).value],spec.coordinates);
    await page.selectOption('#step','80');await ready('missing');
    await page.setInputFiles('#file',path.join(parent,spec.parent_name));await ready('native');
    assert.deepEqual([(await point(0)).value,(await point(5119)).value],spec.final_coordinates);
    assert.deepEqual(await scale(),[-spec.scale,spec.scale]);
    await page.fill('#search','no-matching-species-xyz');await page.waitForFunction(()=>document.querySelector('#fig').dataset.ready==='empty');
    assert.equal(await page.locator('#raw').textContent(),'无');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({errors,cases:196,example:spec.id,views:3,coordinates:5120,
      sample:spec.coordinates,final:spec.final_coordinates,lockedScale:true,missing:true,badDigestRejected:true}));
  } finally { await browser.close(); }
}
main().catch(err=>{console.error(err);process.exitCode=1});
