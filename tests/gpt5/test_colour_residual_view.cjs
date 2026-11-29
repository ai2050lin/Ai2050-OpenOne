const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function test(dir){
  const checks=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
  process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');
  await fs.mkdir(process.env.TMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--disable-background-networking']});
  try{
    const page=await browser.newPage(),errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    await page.goto(pathToFileURL(path.join(dir,'物品原值-3D.html')).href);
    assert.equal(await page.locator('#pair option').count(),576);
    const read=id=>page.locator('#'+id).textContent();
    for(const q of checks.probes){
      await page.locator('#query').fill(q.name);assert.equal(await page.locator('#pair option').count(),6);
      await page.locator('#query').fill(q.case);
      await page.waitForFunction(k=>current?.id===k&&arr&&points.length===17408,q.pair);
      await page.locator('#unit').fill(String(q.unit));
      const [l,r]=q.values;
      assert.deepEqual((await read('raw')).split(' / ').map(Number),[l,r,r-l]);
      const tok=await read('tokens'),ans=await read('answers'),donor=await read('donor');
      q.position.forEach((v,i)=>assert(tok.includes(v+' / '+q.token[i])));
      for(const word of q.actual.flat())assert(ans.includes(word));
      for(const ends of q.donors)assert(donor.includes(ends.join(' / ')));
      if(q.pred.own!==undefined){
        const [ml,mr]=q.means, diff=mr-ml;
        for(const [method,p] of Object.entries({...q.pred,zero:0})){
          await page.locator('#method').selectOption(method);
          const expected=[ml,mr,diff,r-l-diff,p,diff+p];
          const values=(await read('adjust')).split(' / ').map(Number);
          expected.forEach((v,i)=>assert(Math.abs(v-values[i])<1e-9));
        }
      }else{
        assert(await page.locator('#method').isDisabled());
        if(q.scope==='discovery') assert.equal(await read('adjust'),'无');
        else assert((await read('adjust')).endsWith(' / 无 / 无'));
      }
    }
    const point=await page.evaluate(()=>{
      const i=points.findIndex(p=>p[1]>8&&p[1]<332&&Math.abs(p[1]-170)>40);
      return {i,xy:points[i]};
    });
    const box=await page.locator('#plot').boundingBox();
    await page.mouse.click(box.x+box.width*point.xy[0]/980,box.y+box.height*point.xy[1]/340);
    assert.equal(await page.locator('#unit').inputValue(),String(point.i));
    await page.locator('#query').fill('not in the archive 000');
    assert.equal(await read('adjust'),'无');assert.equal(await read('raw'),'无');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({questions:1152,pairs:576,
      tested:checks.probes.map(q=>q.pair),units:17408,clicked:point.i,errors}));
  }finally{await browser.close()}
}
test(path.resolve(process.argv[2])).catch(e=>{console.error(e);process.exitCode=1});
