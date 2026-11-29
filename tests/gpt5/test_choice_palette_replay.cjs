const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const folder = path.resolve(process.argv[2]);
  const checks = JSON.parse(await fs.readFile(path.join(folder,'view-check.json'),'utf8'));
  process.env.TMP = process.env.TEMP = path.join(folder,'browser-tmp');
  await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser = await chromium.launch({
    headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']
  });
  try {
    const page = await browser.newPage();
    const errors=[], done=[];
    page.on('pageerror',e=>errors.push(String(e)));
    const base=pathToFileURL(path.join(folder,checks.page)).href;
    for (const row of checks.items) {
      await page.goto(base+'#'+encodeURIComponent(row.id));
      for (const mode of ['votes','tokens']) {
        await page.selectOption('#mode',mode);
        const key=row.id+'|'+mode;
        await page.waitForFunction(id=>document.querySelector('#fig').dataset.ready===id,key);
        assert.deepEqual(JSON.parse(await page.locator('#source').textContent()),row.source);
        assert.equal(await page.locator('#native').textContent(),row.missing);
        const hit = row[mode];
        const result=await page.locator('#fig').evaluate((f,i)=>{
          f.emit('plotly_click',{points:[{pointNumber:i}]});
          return [f.data[0].z[i],f.data[0].z.length,f.layout.scene.zaxis.range];
        },hit.index);
        assert.deepEqual(result,[hit.value.z,hit.count,mode==='votes'?[0,1]:[0,151935]]);
        assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()),hit.value);
      }
      await page.fill('#search',row.alias);
      assert.ok(await page.locator('#items option').count()>=1);
      done.push(row.id);
    }
    await page.fill('#search','ai2050-no-palette-match');
    await page.waitForFunction(()=>document.querySelector('#fig').dataset.ready==='empty');
    assert.equal(await page.locator('#raw').textContent(),'无');
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({items:checks.n,checked:done,empty:true,errors}));
  } finally {
    await browser.close();
  }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
