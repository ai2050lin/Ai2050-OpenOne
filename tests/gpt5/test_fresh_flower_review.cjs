const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const dir = path.resolve(process.argv[2]);
  const v = JSON.parse(await fs.readFile(path.join(dir, 'view-check.json'), 'utf8'));
  process.env.TMP = process.env.TEMP = path.join(dir, 'browser-tmp');
  await fs.mkdir(process.env.TEMP, {recursive:true});
  const browser = await chromium.launch({headless:true, executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const p = await browser.newPage(), errors = [];
    p.on('pageerror', err => errors.push(String(err)));
    await p.goto(pathToFileURL(path.join(dir,v.page)).href+'#'+encodeURIComponent(v.id));
    const wait = state => p.waitForFunction(s=>document.querySelector('#fig').dataset.ready===s,state,{timeout:90000});
    const plot = p.locator('#fig');
    const raw = async point => {
      await plot.evaluate((f,i)=>f.emit('plotly_click',{points:[{pointNumber:i}]}),point);
      return JSON.parse(await p.locator('#raw').textContent());
    };
    await wait(v.id+'|hs|40|2|20');
    assert.equal(await p.locator('#item option').count(),v.n);
    assert.equal((await raw(0)).value,v.initial);
    const locked = await plot.evaluate(f=>f.data[0].marker.cmax);
    await p.selectOption('#pos','0');await wait(v.id+'|hs|40|0|20');
    await p.selectOption('#layer','0');await wait(v.id+'|hs|0|0|20');
    assert.equal(await plot.evaluate(f=>f.data[0].marker.cmax),locked);
    const embedded = await raw(1);
    await p.setInputFiles('#file',path.join(dir,v.hp));await wait(v.id+'|hs|0|0|5120');
    assert.deepEqual(await raw(embedded.index),embedded);
    await p.selectOption('#field','g');await wait(v.id+'|g|40|2|52');
    assert.equal((await raw(0)).value,v.g);
    await p.setInputFiles('#file',path.join(dir,v.bp));await wait(v.id+'|g|40|2|17408');
    assert.equal((await raw(v.unit)).value,v.g);
    for(const f of ['u','a']){await p.selectOption('#field',f);await wait(v.id+'|'+f+'|40|2|17408');assert.equal((await raw(v.unit)).index,v.unit)}
    await p.evaluate(id=>{location.hash=encodeURIComponent(id)},v.missing);await wait(v.missing);
    assert.match(await plot.textContent(),/^无 · /);
    assert.equal(await p.locator('#raw').textContent(),'无');
    await p.fill('#search','zzxx-no-such-item');await wait('empty');
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({errors,case_count:v.n,case:v.id,missing:v.missing,scale_locked:true,
      verified_native_residual_width:5120,verified_native_mlp_width:17408,mlp_fields:['g','u','a'],embedded}));
  } finally {await browser.close();}
}
main().catch(err=>{console.error(err);process.exitCode=1});
