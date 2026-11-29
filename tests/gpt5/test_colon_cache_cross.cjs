const assert=require('node:assert/strict'),fs=require('node:fs/promises'),path=require('node:path');
const {pathToFileURL}=require('node:url'),{chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function test(){
 const d=path.resolve(process.argv[2]);process.env.TEMP=process.env.TMP=path.join(d,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
 const m=JSON.parse(await fs.readFile(path.join(d,'view-check.json'),'utf8'));const all=(await fs.readFile(path.join(d,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
 const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});const errors=[],checked=[];
 try{
  const p=await b.newPage(),fig=p.locator('#fig'),ready=k=>p.waitForFunction(w=>document.querySelector('#fig').dataset.ready===w,k);p.on('pageerror',e=>errors.push(String(e)));
  await p.goto(pathToFileURL(path.join(d,m.page)).href);assert.equal(await p.locator('#item option').count(),all.length);
  for(const s of m.samples){
   const r=all.find(v=>v.case_id===s.id);await p.selectOption('#mode','cells');await p.fill('#search',r.noun);await p.selectOption('#item',s.id);
   assert.equal(await p.locator('#prompt').textContent(),r.prompt);assert.deepEqual(JSON.parse(await p.locator('#prefix').textContent()),[...r.input_ids,25]);
   await p.selectOption('#arm','native');await p.selectOption('#word',String(r.ids[0]));await ready([s.id,'cells','native',r.ids[0]].join('|'));
   assert.deepEqual(await fig.evaluate(f=>f.data[0].customdata),r.cells.filter(c=>c.kl!==null).map(c=>[c.cache,c.word,c.kl,c.top[0],c.top[1]]));
   await p.selectOption('#mode','raw');await p.locator('#file').setInputFiles(path.join(d,r.fields));
   for(const c of r.cells){
    await p.selectOption('#arm',c.cache);await p.selectOption('#word',String(c.word));
    const di=r.ids[['native','noun','rotated'].indexOf(c.cache)]===c.word;
    for(const [k,t] of [0,1532,s.vocab-1].entries()){
     await p.locator('#token').fill(String(t));await p.locator('#token').dispatchEvent('change');await ready([s.id,'raw',c.cache,c.word,t,r.fields].join('|'));
     const pt=await fig.evaluate((f,t)=>f.data[0].customdata[t%1024],t);assert.equal(pt[0],t);assert.equal(pt[1],s.coordinates[c.cache+':'+c.word][k]);
     if(k===1){await fig.evaluate((f,x)=>f.emit('plotly_click',{points:[{customdata:x}]}),pt);assert.deepEqual(JSON.parse(await p.locator('#point').textContent()),pt)}
    }
    assert.ok((await p.locator('#status').textContent()).includes(di?'原生对角':'诊断性交叉'));
    assert.equal(await p.locator('#answer').textContent(),di?r.parent_raw[c.cache]:'无（此交叉只采第三步）');
   }checked.push(s.id)
  }
  await p.fill('#search','xxx_missing_case');await ready('empty');assert.equal(await p.locator('#prompt').textContent(),'无');
  assert.deepEqual(errors,[]);await fs.writeFile(path.join(d,'browser.json'),JSON.stringify({cases:all.length,checked,errors,empty:true}));console.log('Verified',checked.length,'cases')
 }finally{await b.close()}
}
test().catch(e=>{console.error(e);process.exitCode=1});
