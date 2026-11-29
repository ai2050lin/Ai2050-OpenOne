const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function check(){
 const folder=path.resolve(process.argv[2]),read=async n=>JSON.parse(await fs.readFile(path.join(folder,n),'utf8'));
 const cfg=await read('view-check.json'),spec=await read('material.json'),rows=(await fs.readFile(path.join(folder,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
 process.env.TEMP=process.env.TMP=path.join(folder,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
 const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
 let checked=[],ranges={},errors=[];
 try{
  const p=await b.newPage();p.on('pageerror',e=>errors.push(String(e)));
  const ready=s=>p.waitForFunction(k=>document.querySelector('#fig').dataset.ready===k,s);
  await p.goto(pathToFileURL(path.join(folder,cfg.page)).href+'#'+encodeURIComponent(cfg.samples[0]));await ready(cfg.samples[0]+'|prediction|pooled-'+spec.words[0]);
  assert.equal(await p.locator('#item option').count(),416);
  for(const key of cfg.samples){
   const r=rows.find(v=>v.case_id===key);await p.fill('#search',r.noun);await p.selectOption('#item',key);await p.selectOption('#mode','prediction');
   for(const f of ['pooled','lower','title','first']){
    await p.selectOption('#form',f);await p.selectOption('#word','silver');await ready(key+'|prediction|'+f+'-silver');
    assert.equal(await p.textContent('#prompt'),r.prompt);assert.equal(await p.textContent('#output'),r.output);const peer=rows.find(v=>v.case_id===r.other_case);assert.equal(await p.textContent('#pair'),peer?peer.prompt+' → '+peer.output:'无');
    const t=JSON.parse(await p.textContent('#trace'));assert.deepEqual(t.input,r.input_ids);assert.deepEqual(t.generated,r.generated);assert.deepEqual(t.span,r.span);assert.equal(t.request_token_index,r.changed);
    if(r.metrics){const g=await p.locator('#fig').evaluate(el=>({actual:el.data[0].z,forecast:el.data[1].z,range:el.layout.scene.zaxis.range}));assert.deepEqual(g.actual,r.metrics[f].actual);assert.deepEqual(g.forecast,r.metrics[f].predicted);if(ranges.pred)assert.deepEqual(ranges.pred,g.range);ranges.pred=g.range}
    else assert.equal(await p.textContent('#point'),'无');if(r.metrics && !r.wrong_identity)assert.match(JSON.parse(await p.textContent('#point')).wrong,/无/);
   }
   await p.selectOption('#mode','source');
   for(const i of [0,401,5119]){
    await p.locator('#coord').fill(String(i));await p.locator('#coord').dispatchEvent('change');await ready(key+'|source|'+i);
    if(r.shared_field){
      const point=JSON.parse(await p.textContent('#point'));assert.deepEqual(point,{coordinate:i,...cfg.anchors[key][String(i)]});
      const g=await p.locator('#fig').evaluate((el,j)=>({count:el.data[0].z.length,value:el.data[0].z[j],range:el.layout.scene.zaxis.range}),i);
      assert.equal(g.count,5120);assert.equal(g.value,point.color);if(ranges.source)assert.deepEqual(ranges.source,g.range);ranges.source=g.range
    }else assert.match(await p.textContent('#missing'),/无/);
   }
   if(r.shared_field){await p.locator('#fig').evaluate(el=>el.emit('plotly_click',{points:[{pointNumber:401}]}));await ready(key+'|source|401')}
   checked.push(key);
  }
  await p.fill('#search','__no_noun__');await ready('empty');assert.equal(await p.textContent('#point'),'无');assert.deepEqual(errors,[]);
  await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({checked,rows:rows.length,ranges,errors,empty:true}));console.log('Passed',checked.length,'case replays.');
 }finally{await b.close()}
}
check().catch(e=>{console.error(e);process.exitCode=1});
