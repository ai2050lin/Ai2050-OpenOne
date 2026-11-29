const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function test(dir){
  const v=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
  process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-networking']});
  try{
    const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
    await page.goto(pathToFileURL(path.join(dir,'物品原值-3D.html')).href);assert.equal(await page.locator('#pair option').count(),576);
    for(const e of v.probes){
      await page.locator('#query').fill(e.name);assert.equal(await page.locator('#pair option').count(),6);
      await page.locator('#query').fill(e.case);await page.waitForFunction(id=>current?.id===id&&arr&&points.length===17408,e.pair);
      await page.locator('#unit').fill(String(e.unit));
      const [a,b]=e.values,d=b-a,delta=side=>side.map(([x,y])=>y-x);
      const x=delta(e.own),z=delta(e.peer),own=(x[0]+x[1])/2,peer=(z[0]+z[1])/2;
      const methods={own_scaled:v.scale[0]*own,peer_scaled:v.scale[1]*peer,own,peer,own_first:x[0],peer_first:z[0],common:(own+peer)/2,zero:0};
      if(e.pred.own_scaled!==undefined){
        assert(Math.abs(e.pred.own_scaled-methods.own_scaled)<1e-12);
        for(const [key,val] of Object.entries(methods)){
          await page.locator('#method').selectOption(key);const shown=(await page.locator('#raw').textContent()).split(' / ').map(Number);
          assert.deepEqual(shown.slice(0,3),[a,b,d]);assert(Math.abs(shown[3]-val)<1e-11);
        }
      }else{assert(await page.locator('#method').isDisabled());assert((await page.locator('#raw').textContent()).endsWith(' / 无'))}
      const words=await page.locator('#answers').textContent(),tokens=await page.locator('#tokens').textContent(),donors=await page.locator('#donor').textContent();
      e.output.forEach(s=>assert(words.includes(s)));e.token.forEach((t,i)=>assert(tokens.includes(e.position[i]+' / '+t)));
      for(const pair of [...e.own,...e.peer])assert(donors.includes(pair.join(' / ')));
    }
    const p=await page.evaluate(()=>{const i=points.findIndex(p=>p[1]>8&&p[1]<332&&Math.abs(p[1]-170)>40);return {i,xy:points[i]}});
    const b=await page.locator('#plot').boundingBox();await page.mouse.click(b.x+b.width*p.xy[0]/980,b.y+b.height*p.xy[1]/340);
    assert.equal(await page.locator('#unit').inputValue(),String(p.i));
    await page.locator('#query').fill('unlisted flower test abc');assert.equal(await page.locator('#raw').textContent(),'无');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({questions:1152,pairs:576,probes:v.probes,clicked:p.i,errors}));
  }finally{await browser.close()}
}
test(path.resolve(process.argv[2])).catch(e=>{console.error(e);process.exitCode=1});
