const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
(async()=>{
  const d=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(d,'validation.json'),'utf8'));
  process.env.TEMP=path.join(d,'browser-tmp');process.env.TMP=process.env.TEMP;await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try{
    const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));await page.goto(pathToFileURL(path.join(d,'馆藏标本与照片色名-3D.html')).href);
    const ready=id=>page.waitForFunction(n=>document.querySelector('#fig').dataset.case===String(n),id);
    await ready(v.first);assert.equal(await page.locator('#item option').count(),v.case_count);
    const value=await page.evaluate(()=>{let f=document.querySelector('#fig');f.emit('plotly_click',{points:[{curveNumber:0,pointNumber:150}]});return Number(document.querySelector('#value').dataset.raw)});
    assert.equal(value,v.nm700);assert.ok((await page.locator('#value').textContent()).includes(v.voucher));
    await page.selectOption('#item',String(v.missing));await ready(v.missing);assert.ok((await page.locator('#value').textContent()).includes('无可核验'));
    await page.fill('#find',v.voucher);await page.locator('#find').press('Tab');await page.waitForFunction(()=>!!document.querySelector('#fig').data?.length);assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(d,'browser-check.json'),JSON.stringify({errors,nm:700,value,missing:true,search:v.voucher,options:v.case_count}));
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
