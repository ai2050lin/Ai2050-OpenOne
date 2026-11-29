const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main(){
 const d=path.resolve(process.argv[2]);process.env.TEMP=process.env.TMP=path.join(d,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
 const cfg=JSON.parse(await fs.readFile(path.join(d,'view-check.json'),'utf8'));
 const load=async n=>(await fs.readFile(path.join(d,n),'utf8')).trim().split('\n').map(JSON.parse);
 const rows=await load('case_results.jsonl'),pairs=await load('pairs.jsonl'),con=JSON.parse(await fs.readFile(path.join(d,'conclusion.json'),'utf8'));
 const all=new Map(rows.map(r=>[r.case_id,r])), subjects=new Map(pairs.map(p=>[p.noun,p]));
 const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
 const errors=[],checked=[];
 try{
  const page=await b.newPage(),fig=page.locator('#fig'),ready=k=>page.waitForFunction(key=>document.querySelector('#fig').dataset.ready===key,k);
  page.on('pageerror',e=>errors.push(String(e)));
  for(const [idx,s] of cfg.samples.entries()){
   const r=all.get(s.id),m=subjects.get(r.noun),pair=m.answers.map(k=>all.get(k));
   if(idx===0)await page.goto(pathToFileURL(path.join(d,cfg.page)).href+'#'+encodeURIComponent(s.id));
   else{await page.fill('#search',r.noun);await page.selectOption('#item',s.id);await page.selectOption('#mode','scores')}
   await ready([s.id,'scores',0].join('|'));
   if(idx===0)assert.equal(await page.locator('#item option').count(),rows.length);
   assert.equal(await page.locator('#prompt').textContent(),r.prompt);assert.equal(await page.locator('#answer').textContent(),r.text);
   assert.equal(await page.locator('#other').textContent(),pair[1-r.frame].text);
   assert.deepEqual(JSON.parse(await page.locator('#prefix').textContent()),r.input_ids);
   assert.match(await page.locator('#status').textContent(),new RegExp(m.category));
   const alt=await page.locator('#alt').textContent();assert.match(alt,m.alternate[r.frame]?/另一套历史英文问法原答/:/无/);
   const actual=await fig.evaluate(f=>f.data[0].z);assert.deepEqual(actual,pair.flatMap(q=>q.scores));
   for(const k of [0,1]){
    await page.selectOption('#mode',String(k));
    for(const [ix,j] of [0,127,512,5119].entries()){
     await page.fill('#coordinate',String(j));await page.locator('#coordinate').dispatchEvent('change');
     await ready([s.id,k,j].join('|'));
     const point=[r.frame,j,s.fields[k][ix]];assert.deepEqual(JSON.parse(await page.locator('#point').textContent()),point);
     const hit=await fig.evaluate((f,[a,z])=>f.data[0].customdata.find(v=>v[0]===a&&v[1]===z),[r.frame,j]);assert.deepEqual(hit,point);
     if(ix===2){await fig.evaluate((f,x)=>f.emit('plotly_click',{points:[{customdata:x}]}),hit);assert.deepEqual(JSON.parse(await page.locator('#point').textContent()),point)}
    }
   }
   checked.push(s.id);
  }
  await page.fill('#search','no_such_physical_object__');await ready('empty');assert.equal(await page.locator('#prompt').textContent(),'无');
  assert.deepEqual(errors,[]);await fs.writeFile(path.join(d,'browser.json'),JSON.stringify({cases:rows.length,checked,errors,empty:true,calibrated:con.calibrated}));console.log('Verified',checked.length,'question selections, BF16 coordinates and absence states');
 }finally{await b.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
