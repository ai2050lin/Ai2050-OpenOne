const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main(){
 const dir=path.resolve(process.argv[2]),load=async n=>JSON.parse(await fs.readFile(path.join(dir,n),'utf8'));
 const cfg=await load('view-check.json'),s=await load('score-fields.json'),rows=(await fs.readFile(path.join(dir,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
 process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
 const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
 const checked=[],errors=[],ranges={};
 try{
  const p=await b.newPage();p.on('pageerror',e=>errors.push(String(e)));
  const ready=key=>p.waitForFunction(k=>document.querySelector('#fig').dataset.ready===k,key);
  await p.goto(pathToFileURL(path.join(dir,cfg.page)).href+'#'+encodeURIComponent(cfg.samples[0]));
  await ready(cfg.samples[0]+'|words|'+s.targets[0]);assert.equal(await p.locator('#item option').count(),108);
  for(const key of cfg.samples){
   const r=rows.find(v=>v.case_id===key);await p.fill('#search',r.noun);await p.selectOption('#item',key);
   await p.selectOption('#mode','words');await p.selectOption('#word','silver');await ready(key+'|words|silver');
   assert.equal(await p.textContent('#answer'),r.output);assert.equal(await p.textContent('#prompt'),r.prompt);
   assert.equal(await p.textContent('#peer'),rows.find(x=>x.case_id===r.peer)?.output??(r.arm==='anchor'?'无':rows.find(x=>x.id===r.id&&x.arm!=='anchor'&&x.arm!==r.arm).output));
   let trace=JSON.parse(await p.textContent('#trace'));assert.deepEqual(trace.input,r.input_ids);assert.deepEqual(trace.output,r.generated);
   const val=JSON.parse(await p.textContent('#point'))[0],j=s.words.indexOf('silver');assert.equal(val.id,s.ids[j]);assert.equal(val.logit,r.chosen_logits[j]);assert.equal(val.logp,val.logit-r.logz);
   await p.selectOption('#mode','delta');await ready(key+'|delta|silver');
   if(r.effect)assert.equal(JSON.parse(await p.textContent('#point')).net,r.effect.net[s.targets.indexOf('silver')]);else assert.match(await p.textContent('#point'),/无/);
   await p.selectOption('#mode','state');
   for(const [l,pos,n,ai] of [['after20',0,0,0],['after20',1,401,1],['after39',2,401,1],['after39',3,5119,2]]){
    await p.selectOption('#layer',l);await p.selectOption('#site',String(pos));await p.locator('#coord').fill(String(n));await p.locator('#coord').dispatchEvent('change');await ready(key+'|state|'+l+'/'+pos+'/'+n);
    const a=JSON.parse(await p.textContent('#point'));assert.equal(a.value,cfg.anchors[key][l][pos][ai]);assert.equal(a.token.id,r.input_ids[r.sites[pos]]);
    const ax=await p.locator('#fig').evaluate(el=>({count:el.data[0].z.length,range:el.layout.scene.zaxis.range}));
    assert.equal(ax.count,5120);if(ranges.state)assert.deepEqual(ranges.state,ax.range);ranges.state=ax.range;
   }
   checked.push(key)
  }
  await p.fill('#search','____nothing____');await ready('empty');assert.equal(await p.textContent('#point'),'无');assert.deepEqual(errors,[]);
  await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({checked,rows:rows.length,ranges,empty:true,errors}));console.log('Checked',checked.length,'real native replays');
 }finally{await b.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
