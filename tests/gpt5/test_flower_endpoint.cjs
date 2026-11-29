const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const { pathToFileURL } = require('node:url');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const folder = path.resolve(process.argv[2]);
  const spec = JSON.parse(await fs.readFile(path.join(folder, 'view-check.json'), 'utf8'));
  process.env.TMP = process.env.TEMP = path.join(folder, 'browser-tmp');
  await fs.mkdir(process.env.TEMP, { recursive: true });
  const browser = await chromium.launch({headless:true, executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(String(error)));
    await page.goto(pathToFileURL(path.join(folder,spec.page)).href+'#'+encodeURIComponent(spec.id));
    await page.waitForFunction(id => document.querySelector('#fig').dataset.ready===id,spec.id);
    assert.equal(await page.locator('#item option').count(),196);
    const raw = async () => JSON.parse(await page.locator('#raw').textContent());
    const click = async n => page.locator('#fig').evaluate((f,i)=>f.emit('plotly_click',{points:[{pointNumber:i}]}),n);
    await click(0);assert.deepEqual(await raw(),spec.raw);
    await page.selectOption('#metric','units');
    await page.waitForFunction(()=>document.querySelector('#fig').data[0].z.length===17408);
    await click(0);assert.deepEqual(await raw(),spec.modes.units);
    await page.fill('#unit','17407');assert.deepEqual(await raw(),spec.last_unit);
    await click(17407);assert.deepEqual(await raw(),spec.last_unit);
    const bounds=()=>page.locator('#fig').evaluate(f=>[f.data[0].marker.cmin,f.data[0].marker.cmax]);
    const first=await bounds();
    await page.selectOption('#item',{index:0});
    await page.waitForFunction(()=>document.querySelector('#fig').dataset.ready===decodeURIComponent(location.hash.slice(1)));
    assert.deepEqual(await bounds(),first);
    await page.fill('#search','no-such-xyz');await page.waitForFunction(()=>document.querySelector('#fig').dataset.ready==='empty');
    assert.equal(await page.locator('#raw').textContent(),'无');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({errors,n:spec.n,example:spec.id,unitCount:17408,raw:spec.raw,last:spec.last_unit,scaleLocked:true,empty:true}));
  } finally { await browser.close(); }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
