const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function run(dir){
  const expected=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
  process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-networking']});
  try{
    const page=await browser.newPage();const errors=[];page.on('pageerror',e=>errors.push(String(e)));
    await page.goto(pathToFileURL(path.join(dir,'物品原值-3D.html')).href);
    assert.equal(await page.locator('#pair option').count(),expected.pairs);
    for(const p of expected.probes){
      await page.locator('#query').fill(p.lookup);assert((await page.locator('#pair option').count())>=1);
      await page.locator('#query').fill(p.id);await page.waitForFunction(id=>current?.id===id&&left&&right,p.id);
      await page.locator('#layer').selectOption('mlp');await page.locator('#unit').fill(String(p.unit));
      if(p.forecasts){
        for(const [i,m] of ['b8','pooled','peer','zero'].entries()){
          await page.locator('#method').selectOption(m);
          const raw=(await page.locator('#raw').textContent()).split(' / ').map(Number);
          assert.deepEqual(raw,[...p.a,p.delta,p.forecasts[i]]);
        }
      }else{
        assert(await page.locator('#method').isDisabled());assert((await page.locator('#raw').textContent()).endsWith(' / 无'));
      }
      assert.equal(await page.evaluate(()=>points.length),17408);
      await page.locator('#layer').selectOption('early');await page.locator('#unit').fill(String(p.coord));
      const fields=(await page.locator('#raw').textContent()).split(' / ');
      assert.deepEqual(fields.slice(0,3).map(Number),[...p.e,p.e[1]-p.e[0]]);assert.equal(fields[3],'无');
      assert.equal(await page.evaluate(()=>points.length),5120);
      const answers=await page.locator('#answers').textContent(),tokens=await page.locator('#tokens').textContent();
      for(let j=0;j<2;j++){
        assert(answers.includes(p.words[j]+' ('+p.first_ids[j]+')'));
        assert(tokens.includes(p.positions[j].map((k,i)=>k+' / '+p.tokens[j][i]).join('，')));
      }
    }
    const point=await page.evaluate(()=>{const i=points.findIndex(p=>Math.abs(p[1]-170)>45&&p[1]>8&&p[1]<332);return {i,xy:points[i]}});
    const b=await page.locator('#plot').boundingBox();await page.mouse.click(b.x+b.width*point.xy[0]/980,b.y+b.height*point.xy[1]/340);
    assert.equal(await page.locator('#unit').inputValue(),String(point.i));
    await page.locator('#query').fill('unlisted species record');assert.equal(await page.locator('#raw').textContent(),'无');
    assert.deepEqual(errors,[]);await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:expected.cases,pairs:expected.pairs,probes:expected.probes,clicked:point.i,errors}));
  }finally{await browser.close()}
}
run(path.resolve(process.argv[2])).catch(e=>{console.error(e);process.exitCode=1});
