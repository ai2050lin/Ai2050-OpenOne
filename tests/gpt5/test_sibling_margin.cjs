const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function test() {
  const folder = path.resolve(process.argv[2]);
  const info = JSON.parse(await fs.readFile(path.join(folder,'view-check.json'),'utf8'));
  const actual = (await fs.readFile(path.join(folder,'pairs.jsonl'),'utf8')).trim().split('\n').map(line => JSON.parse(line));
  process.env.TMP = process.env.TEMP = path.join(folder,'browser-tmp');
  await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser = await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const p=await browser.newPage(), errors=[], checked=[];
    p.on('pageerror',e => errors.push(String(e)));
    for (const panel of info.panels) {
      await p.goto(pathToFileURL(path.join(folder,info.page)).href+'#'+encodeURIComponent(panel.id));
      await p.waitForFunction(id=>document.querySelector('#fig').dataset.ready===id,panel.id);
      assert.equal(await p.locator('#item option').count(),136);
      assert.equal(await p.locator('#description').textContent(),panel.text);
      const fields=JSON.parse(await p.locator('#records').textContent());
      const original=fields.originals.find(r=>r.case_id===panel.id);
      assert.deepEqual(original,panel.first);
      assert.equal(fields.target_frame,panel.target);
      assert.equal(original.gua.length,4);
      assert.equal(original.completion,null);
      const comparison=actual.find(r=>r.cases.includes(panel.id) && r.target_frame===panel.target-1);
      assert.deepEqual(fields.actual,comparison.contrast);
      assert.deepEqual(fields.predictions,comparison.predictions);
      const scale=await p.locator('#fig').evaluate(fig=>{
        fig.emit('plotly_click',{points:[{pointNumber:0}]});
        return [fig.data[0].marker.cmin,fig.data[0].marker.cmax,fig.data[0].z.length];
      });
      assert.deepEqual(scale,[...info.scale,66]);
      assert.deepEqual(JSON.parse(await p.locator('#raw').textContent()),panel.raw);
      await p.fill('#search',original.name);
      assert.ok(await p.locator('#item option').count()>=2);
      await p.fill('#search','');
      checked.push(panel.id);
    }
    await p.fill('#search','zz-absent-entity');
    await p.waitForFunction(()=>document.querySelector('#fig').dataset.ready==='empty');
    assert.equal(await p.locator('#raw').textContent(),'无');
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({checked,cases:136,scale:info.scale,empty:true,errors}));
  } finally {
    await browser.close();
  }
}
test().catch(e=>{console.error(e);process.exitCode=1;});
