const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function verify(dir){
  const {probes}=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
  const scored=new Map((await fs.readFile(path.join(dir,'write-edges.jsonl'),'utf8')).trim().split(/\r?\n/).map(l=>{const e=JSON.parse(l);return [e.id,e]}));
  process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-networking']});
  try{
    const errors=[],page=await browser.newPage();page.on('pageerror',e=>errors.push(String(e)));
    await page.goto(pathToFileURL(path.join(dir,'物品原值-3D.html')).href+'#'+encodeURIComponent(probes[0].case));
    const text=id=>page.locator('#'+id).textContent();
    for(const q of probes){
      await page.locator('#query').fill(q.name);assert.equal(await page.locator('#pair option').count(),6);
      await page.locator('#query').fill(q.case);
      await page.waitForFunction(k=>current?.id===k&&arr&&points.length===5120,q.pair);
      await page.locator('#unit').fill(String(q.unit));
      assert.equal(await text('native'),q.native.map(v=>v.join(' / ')).join('，'));
      const words=await text('answers'),tok=await text('tokens');q.output.forEach(v=>assert(words.includes(v)));q.tokens.forEach(v=>assert(tok.includes(v.join(' / '))));
      for(const [field,arms] of Object.entries(q.expected)){
        await page.locator('#field').selectOption(field);await page.waitForFunction(()=>!!proj&&points.length===5120);
        for(const [arm,expected] of Object.entries(arms)){
          await page.locator('#arm').selectOption(arm);
          const vals=(await text('detail')).split(' / ').map(Number);assert.equal(vals.length,6);
          expected.forEach((v,i)=>assert(Math.abs(vals[i]-v)<1e-8));
          const s=scored.get(q.pair)[field].arms[arm];
          const sums=(await text('energy')).split(' / ').map(Number);
          assert.deepEqual(sums,[s.total,s.top,s.rest,s.cross]);
          assert(Math.abs(sums[0]-sums.slice(1).reduce((a,b)=>a+b,0))<1e-7);
        }
      }
      if(!scored.has(q.pair)){assert.equal(await text('detail'),'无');assert(await page.locator('#field').isDisabled())}
    }
    await page.locator('#query').fill(probes[0].case);await page.waitForFunction(()=>!!proj&&points.length===5120);
    const p=await page.evaluate(()=>{const i=points.findIndex(p=>p[1]>15&&p[1]<325&&Math.abs(p[1]-170)>55);return {i,xy:points[i]}});
    const b=await page.locator('#plot').boundingBox();await page.mouse.click(b.x+b.width*p.xy[0]/980,b.y+b.height*p.xy[1]/340);
    assert.equal(await page.locator('#unit').inputValue(),String(p.i));
    await page.locator('#query').fill('unlisted flower 000');assert.equal(await text('native'),'无');assert.equal(await text('detail'),'无');
    await page.locator('#query').fill('');assert.equal(await page.locator('#pair option').count(),576);assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:1152,pairs:576,held:192,dimensions:5120,clicked:p.i,checked:probes.map(q=>q.pair),errors}));
  }finally{await browser.close()}
}
verify(path.resolve(process.argv[2])).catch(e=>{console.error(e);process.exitCode=1});
