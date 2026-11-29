const fs=require('node:fs/promises');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
(async()=>{
  const d=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(d,'validation.json'),'utf8'));
  process.env.TEMP=path.join(d,'browser-tmp');process.env.TMP=process.env.TEMP;await fs.mkdir(process.env.TEMP,{recursive:true});
  const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try{
    const p=await b.newPage(),errors=[];p.on('pageerror',e=>errors.push(String(e)));await p.goto(pathToFileURL(path.join(d,'独立标本的羽色光谱-3D.html')).href);
    const ready=async key=>p.waitForFunction(k=>document.querySelector('#fig').dataset.row===String(k),key);
    await ready(v.first);assert.equal(Number(await p.locator('#value').getAttribute('data-raw')),v.first_value);
    await p.click('#ex');assert.ok((await p.locator('#note').textContent()).includes('错羽区'));
    await p.fill('#rid',String(v.external));await p.locator('#rid').press('Tab');await ready('missing-'+v.external);
    await p.locator('#file').setInputFiles(v.file);await ready(v.external);
    const last=await p.evaluate(()=>{let f=document.querySelector('#fig');f.emit('plotly_click',{points:[{customdata:f.data[0].customdata[150],pointNumber:150}]});return Number(document.querySelector('#value').dataset.raw)});
    assert.equal(last,v.last);assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(d,'browser-check.json'),JSON.stringify({errors,first:v.first,original:v.external,last_nm:700,last_value:last,missing_and_reload:true}));
  } finally {await b.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
