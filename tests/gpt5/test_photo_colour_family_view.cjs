const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
(async()=>{
 const dir=path.resolve(process.argv[2]), spec=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
 process.env.TMP=process.env.TEMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
 const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
 try{
  const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
  await page.goto(pathToFileURL(path.join(dir,spec.page)).href+'#'+spec.name);
  const ready=(id,k)=>page.waitForFunction(s=>document.querySelector('#fig').dataset.ready===s,id+'|'+k);
  await ready(spec.name,'unit');assert.equal(await page.locator('#item option').count(),78);
  for(const [k,n,expected] of [['unit',52,spec.value],['head',128,spec.head],['attention',0,spec.attention]]){
   await page.selectOption('#field',k);await ready(spec.name,k);const values=await page.locator('#fig').evaluate(f=>f.data[0].z);
   if(n)assert.equal(values.length,n);assert.equal(values[0],expected);
   await page.locator('#fig').evaluate(f=>f.emit('plotly_click',{points:[{pointNumber:0}]}));assert.ok((await page.locator('#raw').textContent()).includes('= '+expected));
  }
  const cap=()=>page.locator('#fig').evaluate(f=>f.data[0].marker.cmax);const first=await cap();
  const next=await page.locator('#item option').nth(1).getAttribute('value');await page.selectOption('#item',next);await ready(next,'attention');assert.equal(await cap(),first);
  assert.deepEqual(errors,[]);await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({errors,rows:78,channels:128,units:52,locked:true,first:spec.name}));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
