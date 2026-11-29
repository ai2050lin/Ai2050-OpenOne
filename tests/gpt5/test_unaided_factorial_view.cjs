const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main(){
 const folder=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(folder,'view-check.json'),'utf8'));
 const rows=(await fs.readFile(path.join(folder,'case_results.jsonl'),'utf8')).trim().split(/\r?\n/).map(JSON.parse);
 const qs=(await fs.readFile(path.join(folder,'questions.jsonl'),'utf8')).trim().split(/\r?\n/).map(JSON.parse);
 const byId=new Map(rows.map((r,i)=>[r.case_id,[r,qs[i]]]));
 const transfer=process.argv.includes('--transfer');
 const labels=process.argv.includes('--ratings')?JSON.parse(await fs.readFile(path.join(folder,'view-labels.json'),'utf8')):null;
 if(labels) assert.deepEqual(Object.keys(labels).sort(),Array.from(byId.keys()).sort());
 process.env.TEMP=process.env.TMP=path.join(folder,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
 const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
   args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
 try{
  const p=await b.newPage(),url=pathToFileURL(path.join(folder,v.page)).href,errors=[];
  p.on('pageerror',e=>errors.push(String(e)));
  for(const s of v.checks){
   const [r,q]=byId.get(s.id);await p.goto(url+'#'+encodeURIComponent(s.id));
   await p.waitForFunction(id=>document.querySelector('#fig').dataset.ready?.startsWith(id+'/'),s.id);
   await p.selectOption('#pos',{index:s.position});await p.selectOption('#field',s.field);
   await p.waitForFunction(k=>document.querySelector('#fig').dataset.ready===k,[s.id,s.position,s.field].join('/'));
   assert.equal(await p.locator('#item option').count(),v.n);
   const details=await p.locator('#details').textContent();assert.ok(details.includes(q.prompt)&&details.includes(JSON.stringify(r.output)));
   if(labels) assert.ok(details.includes(labels[s.id]));
   if(transfer){
    const d=r.decoder[s.field+'/'+s.position];
    assert.ok(details.includes('跨语言读出 '+d.hue+'，参照色领先分 '+(d.margin>=0?'+':'')+d.margin.toFixed(3)));
   }
   const trace=await p.locator('#fig').evaluate(e=>[e.data[0].z.length,e.data[0].marker.cmin,e.data[0].marker.cmax]);
   assert.deepEqual(trace,[5120,-v.scale,v.scale]);
   await p.locator('#fig').evaluate((e,i)=>e.emit('plotly_click',{points:[{pointNumber:i}]}),s.coordinate);
   assert.deepEqual(JSON.parse(await p.locator('#raw').textContent()),s);
  }
  for(let i=0;i<v.parts.length;i++){
   const r=rows[i*64];await p.goto(url+'#'+encodeURIComponent(r.case_id));
   await p.waitForFunction(id=>document.querySelector('#fig').dataset.ready?.startsWith(id+'/'),r.case_id);
  }
  await p.fill('#find',v.name);assert.equal(await p.locator('#item option').count(),8);
  await p.fill('#find','absent-name-xyz');assert.equal(await p.locator('#raw').textContent(),'无');
  const bad=await b.newPage();await bad.route('**/native-replay-0.js',r=>r.abort());
  await bad.goto(url+'#'+encodeURIComponent(rows[0].case_id));
  await bad.waitForFunction(()=>document.querySelector('#fig').dataset.ready==='missing');
  assert.match(await bad.locator('#fig').textContent(),/未找到/);assert.deepEqual(errors,[]);
  if(labels){
   await p.fill('#find','');
   for(const raw of ['浅黄色','黄色或棕色','棕黄色']){
    const r=rows.find(x=>x.frame===1&&x.ask==='Chinese'&&x.output===raw);assert.ok(r);
    await p.goto(url+'#'+encodeURIComponent(r.case_id));
    await p.waitForFunction(id=>document.querySelector('#fig').dataset.ready?.startsWith(id+'/'),r.case_id);
    const d=await p.locator('#details').textContent();assert.ok(d.includes(labels[r.case_id])&&d.includes(raw));
   }
  }
  const result={cases:v.n,checked:v.checks.length,parts:v.parts.length,empty:true,missing:true,errors};
  if(labels) result.ratingsCases=v.checks.length+3;
  if(transfer) result.transferCases=v.checks.length;
  await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify(result));
 }finally{await b.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
