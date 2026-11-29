const assert=require('node:assert/strict'),fs=require('node:fs/promises'),path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function check(dir){
  const read=async n=>fs.readFile(path.join(dir,n),'utf8');
  const rows=(await read('case_results.jsonl')).trim().split(/\r?\n/).map(JSON.parse),meta=JSON.parse(await read('view-check.json'));
  const x=meta.click;process.env.TMP=process.env.TEMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try{
    const p=await browser.newPage(),errors=[];p.on('pageerror',e=>errors.push(String(e)));
    await p.goto(pathToFileURL(path.join(dir,'物品原值-3D.html')).href);
    assert.equal(await p.locator('#item option').count(),rows.length);
    assert.deepEqual(await p.evaluate(()=>rows),rows);
    await p.fill('#q','cheese');assert.match(await p.locator('#info').textContent(),/未开启/);
    const cheese=await p.locator('#stats tr').filter({hasText:'cheese.n.01'}).textContent();
    assert.match(cheese,/357 张/);assert.match(cheese,/78 张/);assert.equal(await p.locator('#case option').count(),1);
    await p.fill('#q',x.name);await p.selectOption('#case',x.case_id);
    const frame=await (await p.$('#show')).contentFrame();
    await frame.waitForFunction(id=>document.querySelector('#graph')?.dataset.ready===id,x.case_id);
    await frame.selectOption('#field',x.field);
    await frame.waitForFunction(v=>{let e=document.querySelector('#graph');return e.dataset.ready===v.case_id&&e.data?.[0]?.z[v.pos]===v.value},x);
    await frame.locator('#graph').evaluate((e,i)=>e.emit('plotly_click',{points:[{pointNumber:i}]}),x.pos);
    const clicked=JSON.parse(await frame.locator('#value').textContent()),{case_id,site,token,field,coord,value}=x;
    assert.deepEqual(clicked,{case_id,site,token,field,coord,value});
    assert.ok((await frame.locator('#details').textContent()).includes(JSON.stringify(x.answer)));
    await frame.selectOption('#field','B39 门控');await frame.waitForFunction(()=>document.querySelector('#graph').dataset.ready==='missing');
    await p.fill('#q','nonexistent-research-object');assert.equal(await p.locator('#info').textContent(),'无');assert.equal(await p.locator('#show').isVisible(),false);
    assert.deepEqual(errors,[]);await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({records:rows.length,closed:meta.closed_conflicts,clicked,answer:x.answer,empty:true,unmeasured:true,errors}));
  }finally{await browser.close()}
}
check(path.resolve(process.argv[2])).catch(e=>{console.error(e);process.exitCode=1});
