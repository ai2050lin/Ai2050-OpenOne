const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function verify(directory){
 const dir=path.resolve(directory),json=async n=>JSON.parse(await fs.readFile(path.join(dir,n),'utf8'));
 const probes=(await json('view-check.json')).probes,edges=new Map((await fs.readFile(path.join(dir,'token-edges.jsonl'),'utf8')).trim().split(/\r?\n/).map(l=>{const r=JSON.parse(l);return [r.id,r]}));
 const words=await json('winning-words.json');
 process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TMP,{recursive:true});
 const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--disable-background-networking']});
 try{
 const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
 await page.goto(pathToFileURL(path.join(dir,'物品原值-3D.html')).href+'#'+encodeURIComponent(probes[0].case));
 const get=id=>page.locator('#'+id).textContent(), arms=['own','peer','anchor','pre'];
 for(const q of probes){
  await page.locator('#query').fill(q.name);assert.equal(await page.locator('#pair option').count(),6);
  await page.locator('#query').fill(q.case);await page.waitForFunction(k=>current?.id===k&&arr&&points.length===5120,q.pair);
  await page.locator('#unit').fill(String(q.unit));assert.equal(await get('native'),q.native.map(v=>v.join(' / ')).join('，'));
  for(const [i,arm] of arms.entries()){
   if(!edges.has(q.pair))break;
   await page.locator('#method').selectOption(arm);assert.equal(Number(await get('value')),q.values[i]);
   const m=edges.get(q.pair).scores[arm];assert.equal(await get('metric'),m.top_ids.map(k=>words[k]+' ['+k+']').join('，')+' | '+m.probability+' | '+m.rank+' | '+m.kl);
  }
  if(!edges.has(q.pair)){assert.equal(await get('value'),'无');assert(await page.locator('#method').isDisabled())}
  const t=await get('tokens'),a=await get('answers');q.tokens.forEach(v=>assert(t.includes(v.join(' / '))));q.output.forEach(v=>assert(a.includes(v)));
 }
 await page.locator('#query').fill(probes[0].case);await page.waitForFunction(()=>proj&&points.length===5120);
 const p=await page.evaluate(()=>{
  const ranked=points.map((q,j)=>({j,xy:q})).filter(({xy})=>xy[0]>10&&xy[0]<970&&xy[1]>10&&xy[1]<330)
   .sort((a,b)=>Math.abs(b.xy[1]-170)-Math.abs(a.xy[1]-170));
  return ranked.find(({j,xy})=>points.every((q,i)=>i===j||Math.hypot(xy[0]-q[0],xy[1]-q[1])>2));
 });assert(p,'expected an isolated coordinate for pointer selection');
 const b=await page.locator('#plot').boundingBox();await page.mouse.click(b.x+b.width*p.xy[0]/980,b.y+b.height*p.xy[1]/340);
 assert.equal(await page.locator('#unit').inputValue(),String(p.j));await page.locator('#query').fill('unknown-example-0093');
 assert.equal(await get('value'),'无');assert.equal(await get('answers'),'无');
 await page.locator('#query').fill('');assert.equal(await page.locator('#pair option').count(),576);
 assert.deepEqual(errors,[]);await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:1152,pairs:576,held:192,clicked:p.j,errors,examined:probes.map(q=>q.pair)}));
 }finally{await browser.close()}
}
verify(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1});
