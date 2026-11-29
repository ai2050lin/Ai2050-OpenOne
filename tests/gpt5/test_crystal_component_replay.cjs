const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function check() {
  const [dir, prior] = process.argv.slice(2).map(p=>path.resolve(p));
  const json = async (base,name) => JSON.parse(await fs.readFile(path.join(base,name),'utf8'));
  const lines = async (base,name) => (await fs.readFile(path.join(base,name),'utf8')).trim().split(/\r?\n/).map(JSON.parse);
  const panel=await lines(dir,'panel.jsonl'),view=await json(dir,'view-check.json');
  const sources=await Promise.all([dir,prior].map(async d=>new Map((await lines(d,'native-answers.jsonl')).map(r=>[r.case_id,r.output]))));
  const answers=new Map(panel.map(q=>[q.case_id,sources[Number(Boolean(q.reuse))].get(q.reuse||q.case_id)]));
  assert.equal(answers.size,66);assert.equal(sources[0].size,22);assert.equal(sources[1].size,44);
  process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
    const ready=id=>page.waitForFunction(id=>document.getElementById('fig').dataset.ready===id,id);
    const fig=page.locator('#fig');
    await page.goto(pathToFileURL(path.join(dir,view.page)).href+'#'+encodeURIComponent(view.checks[0].id));
    await ready(view.checks[0].id+'/3/embed');assert.equal(await page.locator('#item option').count(),66);
    for(const [i,c] of view.checks.entries()) {
      await page.evaluate(([i,p,f])=>{
        const el=id=>document.getElementById(id);
        el('item').value=String(i);el('pos').selectedIndex=p;el('field').value=f;el('item').dispatchEvent(new Event('change'));
      },[i,c.position,c.field]);
      await ready([c.id,c.position,c.field].join('/'));assert.equal(typeof answers.get(c.id),'string');
      assert.ok((await page.locator('#details').textContent()).includes(JSON.stringify(answers.get(c.id))));
      assert.deepEqual(await fig.evaluate(f=>[f.data[0].z.length,f.data[0].marker.cmin,f.data[0].marker.cmax]),[5120,-view.scale,view.scale]);
      await fig.evaluate((f,i)=>f.emit('plotly_click',{points:[{pointNumber:i}]}),c.coordinate);
      assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()),c);
    }
    for(const term of ['氧化镁','MgO','magnesium oxide']){await page.fill('#find',term);assert.equal(await page.locator('#item option').count(),6);}
    await page.waitForFunction(()=>document.getElementById('fig').dataset.ready.startsWith('mgo/'));
    const current=await page.locator('#fig').evaluate(f=>f.dataset.ready.split('/').slice(0,-2).join('/'));
    await page.selectOption('#field','missingGate');await ready('missingGate/'+current);
    assert.equal(await page.locator('#raw').textContent(),'无');assert.match(await page.locator('#details').textContent(),/未采集/);
    await page.fill('#find','nothing-to-match-909');await ready('empty');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({checked:answers.size,new:22,old:44,lookup:true,missingGate:true,empty:true,errors}));
  } finally {await browser.close();}
}
check().catch(e=>{console.error(e);process.exitCode=1;});
