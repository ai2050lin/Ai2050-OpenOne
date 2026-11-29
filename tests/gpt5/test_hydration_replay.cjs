const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function check() {
  const folder=path.resolve(process.argv[2]);
  const read=async name=>JSON.parse(await fs.readFile(path.join(folder,name),'utf8'));
  const rows=async name=>new Map((await fs.readFile(path.join(folder,name),'utf8')).trim().split(/\r?\n/).map(line=>{
    const r=JSON.parse(line);return [r.case_id,r];
  }));
  const view=await read('view-check.json');
  const questions=await rows('questions.jsonl'),answers=await rows('native-answers.jsonl');
  const identity=process.argv[3]==='identity';
  const fullName=process.argv[3]==='powder-name';
  const expected=fullName?56:identity?98:58;
  assert.equal(answers.size,expected);
  process.env.TEMP=process.env.TMP=path.join(folder,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const page=await browser.newPage(), errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    const fig=page.locator('#fig'), ready=id=>page.waitForFunction(id=>document.getElementById('fig').dataset.ready===id,id);
    await page.goto(pathToFileURL(path.join(folder,view.page)).href+'#'+encodeURIComponent(view.checks[0].id));
    await ready(view.checks[0].id+'/3/embed');assert.equal(await page.locator('#item option').count(),expected);
    for(const [index,c] of view.checks.entries()){
      await page.evaluate(([index,p,f])=>{
        const el=id=>document.getElementById(id);el('item').value=String(index);el('pos').selectedIndex=p;el('field').value=f;
        el('item').dispatchEvent(new Event('change'));
      },[index,c.position,c.field]);
      await ready([c.id,c.position,c.field].join('/'));
      const text=await page.locator('#details').textContent(),q=questions.get(c.id);
      const positions=q.mode==='reverse'?['完整标签末','架号末','问题末','回答前']:['物名末','水数末','问题末','回答前'];
      assert.deepEqual(await page.locator('#pos option').allTextContents(),positions);
      assert.ok(text.includes(q.prompt)&&text.includes(JSON.stringify(answers.get(c.id).output)));
      if(fullName) assert.ok(text.includes(q.source_run?'复用原场':'本轮新测'));
      if(identity){
        if(Object.hasOwn(view.paired,c.id)) assert.ok(text.includes('同条件旧粉末色题 '+JSON.stringify(view.paired[c.id])));
        else assert.ok(!text.includes('同条件旧粉末色题'));
      }
      assert.equal(q.input_ids[q.sites[c.position]],c.token);
      assert.deepEqual(await fig.evaluate(f=>[f.data[0].z.length,f.data[0].marker.cmin,f.data[0].marker.cmax]),[5120,-view.scale,view.scale]);
      await fig.evaluate((f,i)=>f.emit('plotly_click',{points:[{pointNumber:i}]}),c.coordinate);
      assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()),c);
    }
    const base=fullName?14:identity?22:12, hydrate=fullName?6:identity?8:4;
    for(const [term,n] of [['CuSO4',base],['cobalt(II) chloride',base],['硫代硫酸钠',base],['MgCl2·6H2O',hydrate]]){
      await page.fill('#find',term);assert.equal(await page.locator('#item option').count(),n);
    }
    await page.waitForFunction(()=>document.getElementById('fig').dataset.ready.startsWith('magnesium/'));
    const key=await fig.evaluate(e=>e.dataset.ready.split('/').slice(0,-2).join('/'));
    await page.selectOption('#field','gate');await ready('gate/'+key);
    assert.equal(await page.locator('#raw').textContent(),'无');assert.match(await page.locator('#details').textContent(),/未采集/);
    await page.fill('#find','no-match-991144');await ready('empty');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({checked:expected,lockedScale:true,lookup:true,missing:true,errors}));
  } finally {await browser.close();}
}
check().catch(e=>{console.error(e);process.exitCode=1;});
