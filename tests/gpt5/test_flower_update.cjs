const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main(){
  const dir=path.resolve(process.argv[2]),s=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
  process.env.TMP=process.env.TEMP=path.join(dir,'browser-tmp');
  await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try{
    const page=await browser.newPage(),errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    const ready=(axis,metric)=>page.waitForFunction(v=>document.querySelector('#fig').dataset.ready===v,s.id+'|'+axis+'|'+metric);
    const raw=async(curve,index)=>{
      await page.locator('#fig').evaluate((f,a)=>f.emit('plotly_click',{points:[{curveNumber:a[0],pointNumber:a[1]}]}),[curve,index]);
      return JSON.parse(await page.locator('#raw').textContent());
    };
    const bounds=()=>page.locator('#fig').evaluate(f=>[f.data[0].marker.cmin,f.data[0].marker.cmax]);
    await page.goto(pathToFileURL(path.join(dir,s.page)).href+'#'+encodeURIComponent(s.id));await ready(0,0);
    assert.equal(await page.locator('#item option').count(),196);
    assert.equal((await raw(0,0)).value,s.first);assert.equal((await raw(0,79)).value,s.last);
    const parent=await page.locator('#parent').getAttribute('href');
    assert.equal(decodeURIComponent(parent.split('#')[1]),s.id);
    await fs.access(path.resolve(dir,decodeURIComponent(parent.split('#')[0])));
    await page.selectOption('#metric',{index:1});await ready(0,1);assert.notEqual((await raw(1,0)).case,s.id);
    await page.selectOption('#metric',{index:2});await ready(0,2);assert.equal((await raw(1,0)).value,s.other_frame);
    await page.selectOption('#axis',{index:1});await ready(1,2);assert.equal((await raw(0,79)).value,s.reference);
    await page.selectOption('#metric',{index:3});await ready(1,3);assert.equal((await raw(1,79)).value,s.name_factor);
    assert.deepEqual(await bounds(),[-s.bound,s.bound]);
    await page.fill('#search',s.name);await ready(1,3);assert.equal(await page.locator('#item option').count(),2);
    await page.fill('#search','no-matching-plant-xyz');await page.waitForFunction(()=>document.querySelector('#fig').dataset.ready==='empty');
    assert.equal(await page.locator('#raw').textContent(),'无');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({errors,n:196,example:s.id,views:4,axes:2,bound:s.bound,
      last:s.last,nameFactor:s.name_factor,parentLinked:true,exactNameHits:2,empty:true}));
  }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
