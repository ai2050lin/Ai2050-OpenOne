const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function check() {
  const dir=path.resolve(process.argv[2]);
  const load=async n=>JSON.parse(await fs.readFile(path.join(dir,n),'utf8'));
  const rows=async n=>(await fs.readFile(path.join(dir,n),'utf8')).trim().split(/\r?\n/).map(JSON.parse);
  const view=await load('view-check.json'), current=await rows('questions.jsonl');
  const answers=new Map((await rows('native-answers.jsonl')).map(r=>[r.case_id,r.output]));
  const prompts=new Map(current.map(q=>[q.case_id,q.prompt]));
  for(const q of await rows('old-bridge.jsonl')){
    const id='prior/'+path.basename(q.work)+'/'+q.case_id;
    answers.set(id,q.output); prompts.set(id,q.prompt);
  }
  assert.equal(answers.size,83);
  process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp'); await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const page=await browser.newPage(),errors=[]; page.on('pageerror',e=>errors.push(String(e)));
    const ready=id=>page.waitForFunction(v=>document.getElementById('fig').dataset.ready===v,id);
    const fig=page.locator('#fig');
    await page.goto(pathToFileURL(path.join(dir,view.page)).href+'#'+encodeURIComponent(view.checks[0].id));
    await ready(view.checks[0].id+'/3/embed'); assert.equal(await page.locator('#item option').count(),83);
    for(const [i,c] of view.checks.entries()){
      await page.evaluate(([i,p,f])=>{
        const el=id=>document.getElementById(id);
        el('item').value=String(i);el('pos').selectedIndex=p;el('field').value=f;el('item').dispatchEvent(new Event('change'));
      },[i,c.position,c.field]);
      await ready([c.id,c.position,c.field].join('/'));
      const shown=await page.locator('#details').textContent();
      assert.ok(shown.includes(JSON.stringify(answers.get(c.id))) && shown.includes(prompts.get(c.id)));
      assert.deepEqual(await page.locator('#pos option').allTextContents(),(c.id.startsWith('prior/')?['标识前','标识末']:['标识末','形态末']).concat(['问题末','回答前']));
      assert.deepEqual(await fig.evaluate(f=>[f.data[0].z.length,f.data[0].marker.cmin,f.data[0].marker.cmax]),[5120,-view.scale,view.scale]);
      await fig.evaluate((f,n)=>f.emit('plotly_click',{points:[{pointNumber:n}]}),c.coordinate);
      assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()),c);
    }
    for(const [term,num] of [['硝酸钾',14],['KNO3',14],['potassium nitrate',14],['MgO',16],['核黄素',6]]){
      await page.fill('#find',term);assert.equal(await page.locator('#item option').count(),num);
    }
    await page.waitForFunction(()=>document.getElementById('fig').dataset.ready.startsWith('ribo/'));
    const id=await fig.evaluate(e=>e.dataset.ready.split('/').slice(0,-2).join('/'));
    await page.selectOption('#field','missingGate');await ready('missingGate/'+id);
    assert.equal(await page.locator('#raw').textContent(),'无');assert.match(await page.locator('#details').textContent(),/未采集/);
    await page.fill('#find','no-match-991144');await ready('empty');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({checked:83,new:71,old:12,lockedScale:true,lookup:true,empty:true,missingGate:true,errors}));
  } finally {await browser.close();}
}
check().catch(e=>{console.error(e);process.exitCode=1;});
