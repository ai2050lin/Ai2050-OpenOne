const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function test(dir){
  const v=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
  process.env.TMP=process.env.TEMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-networking']});
  try{
    const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
    await page.goto(pathToFileURL(path.join(dir,'物品原值-3D.html')).href);
    assert.equal(await page.locator('#item option').count(),v.cases);
    const select=async id=>{await page.locator('#query').fill(id);await page.waitForFunction(id=>active?.case_id===id&&A&&G,id)};
    for(const e of v.examples){
      await page.locator('#query').fill(e.name);assert((await page.locator('#item option').count())>0);
      await select(e.case);await page.locator('#method').selectOption('only_g');await page.locator('#unit').fill(String(e.unit));
      const vals=(await page.locator('#readout').textContent()).split(' / ').map(Number);
      assert.deepEqual(vals,[e.act,e.grad,e.s,e.forecast]);assert.equal(await page.evaluate(()=>points.length),17408);
      assert((await page.locator('#answer').textContent()).includes(e.full===null?' / 无':' / '+e.full));
      assert((await page.locator('#prompt').textContent()).includes('位置 '+e.position+' · token '+e.token));
      await page.locator('#method').selectOption('only_A');assert.notEqual(await page.locator('#readout').textContent(),vals.join(' / '));
    }
    const pt=await page.evaluate(()=>{let i=points.findIndex(p=>p[0]>20&&p[0]<960&&p[1]>15&&p[1]<325&&Math.abs(p[1]-170)>50);return {i,pos:points[i]}});
    const box=await page.locator('#plot').boundingBox();await page.mouse.click(box.x+pt.pos[0]*box.width/980,box.y+pt.pos[1]*box.height/340);
    assert.equal(await page.locator('#unit').inputValue(),String(pt.i));
    await select(v.unscored);assert(await page.locator('#method').isDisabled());assert((await page.locator('#readout').textContent()).endsWith('/ 无'));
    await select(v.missing);assert.equal(await page.evaluate(()=>points.length),0);
    assert((await page.locator('#readout').textContent()).endsWith('无 / 无 / 无'));
    await page.locator('#query').fill('unknown item abc');assert.equal(await page.locator('#readout').textContent(),'无');
    assert.deepEqual(errors,[]);await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:v.cases,checked:v.examples,clicked:pt.i,errors}));
  }finally{await browser.close()}
}
test(path.resolve(process.argv[2])).catch(err=>{console.error(err);process.exitCode=1});
