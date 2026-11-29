const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function run(dir) {
  const v = JSON.parse(await fs.readFile(path.join(dir, 'view-check.json'), 'utf8'));
  process.env.TEMP = process.env.TMP = path.join(dir, 'browser-tmp');
  await fs.mkdir(process.env.TMP, {recursive:true});
  const browser = await chromium.launch({headless:true, executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe', args:['--disable-background-networking']});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(String(e)));
    const field = id => page.locator('#'+id);
    await page.goto(pathToFileURL(path.join(dir,'物品原值-3D.html')).href+'#'+v.lot);
    assert.equal(await page.evaluate(()=>points.length), v.spectra);
    assert.equal(parseFloat(await field('raw').textContent()), v.value);
    await field('query').fill(v.species);
    assert.ok((await field('item').textContent()).includes(v.lot.slice(4)));
    await field('query').fill(v.lot.slice(4));
    await field('wave').selectOption('600');
    assert.notEqual(parseFloat(await field('raw').textContent()), v.value);
    await field('query').fill(v.missing);
    assert.equal(await field('raw').textContent(),'无');
    assert.ok(await field('wave').isDisabled());
    assert.ok((await field('model').textContent()).includes('神经元原值：无'));
    await field('mode').selectOption('photo');
    const cameras = await field('item').locator('option').count();
    assert.equal(await page.evaluate(()=>points.length), v.rgb_points);
    await field('query').fill(v.camera);
    assert.equal(await field('raw').textContent(), v.rgb.join(' / '));
    await field('query').fill('unlisted clutch');
    assert.equal(await field('item').locator('option').count(), 0);
    await field('mode').selectOption('lot');
    assert.equal(await field('item').locator('option').count()+cameras, v.cases);
    const pt = await page.evaluate(()=>{
      const p = points.filter(v=>v.pos[0]>10 && v.pos[0]<990 && v.pos[1]>10 && v.pos[1]<350)
        .find(a=>points.every(b=>a===b||Math.hypot(a.pos[0]-b.pos[0],a.pos[1]-b.pos[1])>4));
      return {x:p.pos[0],y:p.pos[1],id:rows[p.i].case_id};
    });
    const box = await field('plot').boundingBox();
    await page.mouse.click(box.x+pt.x*box.width/1000,box.y+pt.y*box.height/360);
    assert.equal(await page.evaluate(()=>rows[Number(sel.value)].case_id), pt.id);
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:v.cases,reference:v,cameras,clicked:pt.id,errors}));
  } finally {
    await browser.close();
  }
}

run(path.resolve(process.argv[2])).catch(e=>{console.error(e);process.exitCode=1});
