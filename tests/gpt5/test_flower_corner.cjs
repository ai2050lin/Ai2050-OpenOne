const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function check(folder){
 const dir=path.resolve(folder),read=async n=>JSON.parse(await fs.readFile(path.join(dir,n),'utf8'));
 const {probes}=await read('view-check.json'),words=await read('words.json');
 const rows=new Map((await fs.readFile(path.join(dir,'corner-scores.jsonl'),'utf8')).trim().split(/\r?\n/).map(v=>{const r=JSON.parse(v);return [r.case_id,r]}));
 process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TMP,{recursive:true});
 const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-networking']});
 try{
  const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
  await page.goto(pathToFileURL(path.join(dir,'物品原值-3D.html')).href+'#'+encodeURIComponent(probes[0].case));
  const text=id=>page.locator('#'+id).textContent(),arms=['add','minus_genus','minus_epithet'];
  for(const q of probes){
   await page.locator('#query').fill(q.name);assert.equal(await page.locator('#case option').count(),6);
   await page.locator('#query').fill(q.case);await page.waitForFunction(k=>current===k&&arr&&points.length===5120,q.case);
   await page.locator('#unit').fill(String(q.unit));assert.equal(await text('native'),q.native.join(' / '));
   assert((await text('tokens')).includes(q.token.join(' / ')));assert((await text('answer')).includes(q.output));
   const r=rows.get(q.case);
   if(!r){assert(await page.locator('#arm').isDisabled());assert.equal(await text('pred'),'无');continue}
   for(const [i,a] of arms.entries()){
    await page.locator('#arm').selectOption(a);assert.equal(Number(await text('pred')),q.arms[a].pred);
    const v=r.scores[a];assert.equal(await text('metric'),[v.top_ids.map(k=>words[k]+' ['+k+']').join('、'),v.probability,v.rank,v.kl,v.rmse].join(' / '));
    const donor=await text('donor');r.donors.flat().forEach(k=>assert(donor.includes(k)));
    const parts=(await text('parts')).split('，').map(x=>x.split(' / ').map(Number));
    for(let d=0;d<3;d++)assert.deepEqual(parts[d],q.arms[a].terms[d]);
    const sums=(await text('sum')).split(' / ').map(Number);q.arms[a].sum.forEach((v,i)=>assert(Math.abs(sums[i]-v)<1e-9));
    assert.equal(await text('baselines'),['same','genus','frame','pre'].map(k=>r.scores[k].kl).join(' / '));
   }
  }
  await page.locator('#query').fill(probes[0].case);await page.waitForFunction(()=>proj&&points.length===5120);
  const target=await page.evaluate(()=>points.map((xy,j)=>({j,xy})).filter(p=>p.xy[0]>10&&p.xy[0]<970&&p.xy[1]>10&&p.xy[1]<330).sort((a,b)=>Math.abs(b.xy[1]-170)-Math.abs(a.xy[1]-170)).find(({j,xy})=>points.every((v,i)=>i===j||Math.hypot(v[0]-xy[0],v[1]-xy[1])>2)));
  assert(target);const b=await page.locator('#plot').boundingBox();await page.mouse.click(b.x+b.width*target.xy[0]/980,b.y+b.height*target.xy[1]/340);
  assert.equal(await page.locator('#unit').inputValue(),String(target.j));
  await page.locator('#query').fill('q-not-a-taxon-98765');assert.equal(await text('native'),'无');assert.equal(await text('metric'),'无');
  await page.locator('#query').fill('');assert.equal(await page.locator('#case option').count(),1152);assert.deepEqual(errors,[]);
  await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:1152,held:384,arms:3,dimensions:5120,clicked:target.j,errors,examined:probes.map(q=>q.case)}));
 }finally{await browser.close()}
}
check(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1});
