const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
(async()=>{
 const dir=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(dir,'validation.json'),'utf8'));
 process.env.TEMP=path.join(dir,'browser-tmp');process.env.TMP=process.env.TEMP;await fs.mkdir(process.env.TEMP,{recursive:true});
 const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
 try{
  const page=await b.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
  await page.goto(pathToFileURL(path.join(dir,'rectangle-3d.html')).href+'#'+encodeURIComponent(v.example));
  const ready=k=>page.waitForFunction(k=>document.getElementById('plot').dataset.ready===k,k);
  const point=(i,j=0)=>page.evaluate(([i,j])=>{const p=document.getElementById('plot');p.emit('plotly_click',{points:[{pointNumber:i,curveNumber:j}]});const t=p.data[j];return [t.z[i],t.z.length,t.marker.cmax]},[i,j]);
  await ready(v.example+'|color');assert.equal((await point(0))[0],v.color0);assert.match(await page.locator('#raw').textContent(),/模型/);
  assert.equal(await page.locator('#quartet button').count(),4);
  await page.locator('#field').selectOption('rms');await ready(v.example+'|rms');
  for(let i=0;i<3;i++)assert.equal((await point(4,i))[0],v.end_unit.rms[i]);
  await page.locator('#field').selectOption('residual');await ready('empty');
  await page.locator('#coord').fill('5119');await page.locator('#coord').press('Tab');
  await page.locator('#npz').setInputFiles(path.join(dir,v.field));await ready(v.example+'|residual');
  for(let i=0;i<3;i++)assert.equal((await point(4,i))[0],v.end_unit.coord[i]);
  for(const f of ['g','u','a']){
   await page.locator('#field').selectOption(f);await ready(v.example+'|'+f);
   await page.locator('#index').fill('17407');await page.locator('#index').press('Tab');
   await page.waitForFunction(()=>document.getElementById('plot').data?.[0]?.customdata?.at(-1)===17407);
   assert.equal((await point(255))[0],v.end_unit[f]);
  }
  const lim=(await point(255))[2];await page.locator('#search').fill(v.peer);await ready(v.peer+'|a');assert.equal((await point(255))[2],lim);
  await page.locator('#all').check();await page.waitForFunction(()=>document.getElementById('plot').data?.[0]?.z.length===17408);
  await page.locator('#field').selectOption('head');await ready('empty');assert.match(await page.locator('#plot').textContent(),/未采集/);
  if(v.held){await page.locator('#search').fill(v.held);await page.locator('#field').selectOption('a');await ready('empty');assert.match(await page.locator('#plot').textContent(),/未开封|未运行/);}
  await page.locator('#search').fill('no such flower 023');await ready('empty');assert.equal(await page.locator('#plot').textContent(),'无');
  assert.deepEqual(errors,[]);await fs.writeFile(path.join(dir,'browser-check.json'),JSON.stringify({errors,example:v.example,peer:v.peer,held:v.held,whole:17408,end_unit:v.end_unit,locked:lim}));
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
