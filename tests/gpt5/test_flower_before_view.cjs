const fs=require('node:fs/promises');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function run(dir){
  const expected=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
  process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');
  await fs.mkdir(process.env.TMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-networking']});
  try {
    const page=await browser.newPage(),errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    await page.goto(pathToFileURL(path.join(dir,'物品原值-3D.html')).href);
    assert.equal(await page.locator('#item option').count(),196);
    for(const e of expected.examples){
      await page.locator('#query').fill(e.case);
      await page.waitForFunction(id=>active?.case_id===id && A && points.length===17408,e.case);
      await page.locator('#unit').fill(String(e.unit));
      for(let i=0;i<expected.methods.length;i++){
        await page.locator('#method').selectOption(String(i));
        const obs=(await page.locator('#readout').textContent()).split(' / ').map(Number);
        assert.deepEqual(obs,[e.values[0],e.values[1],e.values[2+i]]);
      }
      assert((await page.locator('#prompt').textContent()).includes('位置 '+e.position+' · token '+e.token));
      assert((await page.locator('#answer').textContent()).startsWith(e.output+' / '));
      assert((await page.locator('#choice').textContent()).includes(e.word));
    }
    const p=await page.evaluate(()=>{const idx=points.findIndex(p=>p[0]>12&&p[0]<968&&p[1]>12&&p[1]<328&&Math.abs(p[1]-170)>42);return {idx,xy:points[idx]}});
    const box=await page.locator('#plot').boundingBox();
    await page.mouse.click(box.x+box.width*p.xy[0]/980,box.y+box.height*p.xy[1]/340);
    assert.equal(await page.locator('#unit').inputValue(),String(p.idx));
    await page.locator('#query').fill('nonexistent records abc');
    assert.equal(await page.locator('#readout').textContent(),'无');
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:196,methods:expected.methods,examples:expected.examples,clicked:p.idx,errors}));
  } finally {await browser.close()}
}
run(path.resolve(process.argv[2])).catch(e=>{console.error(e);process.exitCode=1});
