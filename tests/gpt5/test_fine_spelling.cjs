const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main(){
 const d=path.resolve(process.argv[2]),read=async n=>JSON.parse(await fs.readFile(path.join(d,n),'utf8'));
 const [spec,cfg]=await Promise.all([read('spelling.json'),read('view-check.json')]);
 const rows=(await fs.readFile(path.join(d,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
 const max=new Map(rows.map(r=>[r.case_id,r]));
 process.env.TEMP=process.env.TMP=path.join(d,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
 const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
 const checked=[],errors=[];let range;
 try{
  const p=await b.newPage();p.on('pageerror',e=>errors.push(String(e)));
  const ready=key=>p.waitForFunction(k=>document.querySelector('#fig').dataset.ready===k,key);
  await p.goto(pathToFileURL(path.join(d,cfg.page)).href+'#'+encodeURIComponent(cfg.samples[0]));
  await ready([cfg.samples[0],'lower',spec.words[0]].join('|'));assert.equal(await p.locator('#item option').count(),rows.length);
  for(const id of cfg.samples){
   const r=max.get(id);await p.fill('#search',r.noun);await p.selectOption('#item',id);
   for(const f of spec.forms){
    for(const w of ['silver','amber','umber']){
     await p.selectOption('#form',f);await p.selectOption('#word',w);await ready([id,f,w].join('|'));
     const spelling=spec.mapping[w][f],raw=r.values?.[f][spec.words.indexOf(w)]??null;
     assert.deepEqual(JSON.parse(await p.textContent('#point')),{surface:spelling.text,id:spelling.id,logit:raw});
     assert.equal(await p.textContent('#prompt'),r.prompt);assert.equal(await p.textContent('#output'),r.output);
     const trace=JSON.parse(await p.textContent('#trace'));assert.deepEqual(trace.generated,r.generated_ids);assert.deepEqual(trace.prompt_tokens,r.input_ids);assert.deepEqual(trace.observed,r.outcomes[f]);
     if(raw===null)assert.match(await p.textContent('#missing'),/无/);
     if(!r.values)assert.match(await p.textContent('#fig'),/无/);
     else{
      const values=await p.locator('#fig').evaluate((g,i)=>({z:g.data[i].z,range:g.layout.scene.zaxis.range}),spec.forms.indexOf(f));
      assert.deepEqual(values.z,r.values[f]);
      if(range)assert.deepEqual(range,values.range);else range=values.range;
     }
    }
   }
   if(r.values){await p.locator('#fig').evaluate(fig=>fig.emit('plotly_click',{points:[{customdata:['title','silver']}]}));await ready([id,'title','silver'].join('|'))}
   checked.push(id);
  }
  await p.fill('#search','__no_noun_found__');await ready('empty');assert.equal(await p.textContent('#prompt'),'无');
  assert.deepEqual(errors,[]);await fs.writeFile(path.join(d,'browser.json'),JSON.stringify({rows:rows.length,checked,range,errors,empty:true}));
  console.log('Passed',checked.length,'replay cases including actual token IDs, four forms, missing conditional scores and locked axis.');
 }finally{await b.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
