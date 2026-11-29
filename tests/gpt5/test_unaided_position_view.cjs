const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main(){
  const folder=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(folder,'view-check.json'),'utf8'));
  process.env.TEMP=process.env.TMP=path.join(folder,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try{
    const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
    for(const {coordinate:s,row:r} of v.checks){
      await page.goto(pathToFileURL(path.join(folder,v.page)).href+'#'+encodeURIComponent(r.case_id));
      assert.equal(await page.locator('#item option').count(),v.n);
      assert.equal(await page.locator('#question').textContent(),r.prompt);
      assert.equal(await page.locator('#raw').textContent(),(r.raw||'无')+(r.eos?'':'（截断）'));
      assert.equal(await page.locator('#summary').textContent(),'人类参照 '+r.reference+'　B39 读出　'+r.forecasts.map((c,i)=>['物名','属性词','标点','答前'][i]+' '+c).join('　'));
      const frame=page.frameLocator('#field');await frame.locator('#pos').selectOption({index:s.position});
      await frame.locator('#field').selectOption(s.field);
      const key=[s.id,s.position,s.field].join('/'),fig=frame.locator('#fig[data-ready="'+key+'"]');
      await fig.waitFor();assert.equal(await fig.evaluate(e=>e.data[0].z.length),5120);
      await fig.evaluate((e,i)=>e.emit('plotly_click',{points:[{pointNumber:i}]}),s.coordinate);
      assert.deepEqual(JSON.parse(await frame.locator('#raw').textContent()),s);
    }
    await page.fill('#search','nonexistent-object-xyz');assert.equal(await page.locator('#raw').textContent(),'无');
    assert.equal(await page.locator('#field').isVisible(),false);assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({cases:v.n,checked:v.checks.length,native:v.field_hash,errors,empty:true}));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1});
