const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const folder = path.resolve(process.argv[2]);
  const load = async name => JSON.parse(await fs.readFile(path.join(folder, name), 'utf8'));
  const v = await load('view-check.json'), labels = await load('view-labels.json');
  const url = pathToFileURL(path.join(folder, v.page)).href;
  process.env.TEMP = process.env.TMP = path.join(folder, 'browser-tmp');
  await fs.mkdir(process.env.TEMP, {recursive:true});
  const browser = await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe', headless:true,
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const page=await browser.newPage(),errors=[];
    page.on('pageerror',err=>errors.push(String(err)));
    const plot=page.locator('#fig');
    const ready=key=>page.waitForFunction(k=>document.querySelector('#fig').dataset.ready===k,key);
    const select=async (index,position,field)=>{
      await page.evaluate(([i,p,f])=>{
        const el=id=>document.getElementById(id);
        el('item').value=String(i);el('pos').selectedIndex=p;el('field').value=f;
        el('item').dispatchEvent(new Event('change'));
      },[index,position,field]);
    };
    await page.goto(url+'#'+encodeURIComponent(v.checks.at(-1).id));
    await ready(v.checks.at(-1).id+'/3/after39');
    assert.equal(await page.locator('#item option').count(),v.n);
    for (const [i,c] of v.checks.entries()) {
      await select(i,c.position,c.field);await ready([c.id,c.position,c.field].join('/'));
      const detail=await page.locator('#details').textContent(),label=labels[c.id];
      assert.ok(detail.includes('核对目标 '+label.reference)&&detail.includes(JSON.stringify(label.output))&&detail.includes(label.label));
      assert.deepEqual(await plot.evaluate(e=>[e.data[0].z.length,e.data[0].marker.cmin,e.data[0].marker.cmax]),[5120,-v.scale,v.scale]);
      await plot.evaluate((e,j)=>e.emit('plotly_click',{points:[{pointNumber:j}]}),c.coordinate);
      assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()),c);
    }
    await select(v.n-1,0,'before20');await ready('missing');
    assert.ok((await page.locator('#details').textContent()).includes('旧运行'));
    await select(v.checks.findIndex(c=>c.id==='blank/market'),1,'embed');await ready('missing');
    assert.ok((await page.locator('#details').textContent()).includes('没有名称 token'));
    await page.fill('#find','Calebasse Bosc');assert.equal(await page.locator('#item option').count(),6);
    await page.waitForFunction(()=>document.querySelector('#fig').dataset.ready?.startsWith('calebasse/'));
    await page.fill('#find','absent-id-9281');await ready('empty');
    assert.equal(await page.locator('#raw').textContent(),'无');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({cases:v.n,checked:v.checks.length,empty:true,oldMissing:true,blankMissing:true,errors}));
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
