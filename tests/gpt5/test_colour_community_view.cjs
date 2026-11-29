const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function run(dir){
  const v=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
  process.env.TMP=process.env.TEMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TMP,{recursive:true});
  const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-networking']});
  try{
    const page=await b.newPage();const errors=[];page.on('pageerror',e=>errors.push(String(e)));
    await page.goto(pathToFileURL(path.join(dir,'物品原值-3D.html')).href);
    assert.equal(await page.locator('#item option').count(),v.cases);
    for(const e of v.examples){
      await page.locator('#query').fill(e.name);assert((await page.locator('#item option').count())>=1);
      await page.locator('#query').fill(e.case);await page.waitForFunction(id=>active?.case_id===id&&A&&S,e.case);
      await page.locator('#unit').fill(String(e.unit));
      assert.deepEqual((await page.locator('#values').textContent()).split(' / ').map(Number),[e.act,e.attr]);
      assert((await page.locator('#prompt').textContent()).includes('位置 '+e.position+' · token '+e.token));
      assert((await page.locator('#answer').textContent()).startsWith(e.output+'（ID'));
      if(e.full===null)assert((await page.locator('#answer').textContent()).includes('/ 无'));
      assert.equal(await page.evaluate(()=>points.length),17408);
    }
    const pt=await page.evaluate(()=>{let i=points.findIndex(p=>p[0]>25&&p[0]<950&&p[1]>20&&p[1]<330&&Math.abs(p[1]-175)>50);return {p:points[i],i}});
    const box=await page.locator('#plot').boundingBox();await page.mouse.click(box.x+pt.p[0]*box.width/980,box.y+pt.p[1]*box.height/350);
    assert.equal(await page.locator('#unit').inputValue(),String(pt.i));
    const rejected=await page.evaluate(()=>rows.find(r=>!r.native_valid).case_id);
    await page.locator('#query').fill(rejected);await page.waitForFunction(id=>active?.case_id===id&&A&&S,rejected);
    assert.equal(await page.evaluate(()=>points.length),0);assert((await page.locator('#values').textContent()).endsWith('/ 无'));
    await page.locator('#query').fill('no such object case');assert.equal(await page.locator('#values').textContent(),'无');
    assert.deepEqual(errors,[]);await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:v.cases,checked:v.examples,click_unit:pt.i,errors}));
  }finally{await b.close()}
}
run(path.resolve(process.argv[2])).catch(e=>{console.error(e);process.exitCode=1});
