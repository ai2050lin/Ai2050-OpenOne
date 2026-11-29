const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function run(dir){
  const checks=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
  const frozen=JSON.parse(await fs.readFile(path.join(dir,'frozen-units.json'),'utf8'));
  process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-networking']});
  try{
    const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
    const url=pathToFileURL(path.join(dir,'物品原值-3D.html')).href;
    await page.goto(url+'#'+encodeURIComponent(checks.probes[0].case));
    const value=id=>page.locator('#'+id).textContent();
    for(const q of checks.probes){
      await page.locator('#query').fill(q.name);assert.equal(await page.locator('#pair option').count(),6);
      await page.locator('#query').fill(q.case);await page.waitForFunction(k=>current?.id===k&&arr&&points.length===17408,q.pair);
      await page.locator('#unit').fill(String(q.unit));
      assert.deepEqual((await value('raw')).split(' / ').map(Number),[...q.values,q.values[1]-q.values[0]]);
      const tok=await value('tokens'),ans=await value('answers');
      q.position.forEach((v,i)=>assert(tok.includes(v+' / '+q.token[i])));
      for(const word of [...q.output,...q.references])assert(ans.includes(word));
      for(const [f,expected] of Object.entries(q.forecasts)){
        await page.locator('#gainField').selectOption(f);
        const actual=(await value('gainValues')).split(' / ').map(Number);
        expected.forEach((v,i)=>assert(Math.abs(actual[i]-v)<1e-7));
        for(const k of ['1','4','16','32']){
          await page.locator('#budget').selectOption(k);
          const present=frozen.groups[f][k].top.includes(q.unit);
          assert.equal((await value('membership')).startsWith('入选'),present);
        }
      }
      if(!Object.keys(q.forecasts).length)assert.equal(await value('gainValues'),'无');
    }
    const q=checks.probes[0];await page.locator('#query').fill(q.case);
    await page.waitForFunction(k=>current?.id===k&&arr&&points.length===17408,q.pair);
    const point=await page.evaluate(()=>{const i=points.findIndex(p=>p[1]>20&&p[1]<300&&Math.abs(p[1]-170)>70);return {i,xy:points[i]}});
    const b=await page.locator('#plot').boundingBox();
    await page.mouse.click(b.x+b.width*point.xy[0]/980,b.y+b.height*point.xy[1]/340);
    assert.equal(await page.locator('#unit').inputValue(),String(point.i));
    await page.locator('#query').fill('unlisted colour 000');assert.equal(await value('gainValues'),'无');
    await page.locator('#query').fill('');assert.equal(await page.locator('#pair option').count(),576);
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:1152,comparisons:576,scored:192,units:17408,clicked:point.i,errors,checked:checks.probes.map(x=>x.pair)}));
  }finally{await browser.close()}
}
run(path.resolve(process.argv[2])).catch(e=>{console.error(e);process.exitCode=1});
