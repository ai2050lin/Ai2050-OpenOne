const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
(async()=>{
 const d=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(d,'diagonal-validation.json'),'utf8'));
 process.env.TEMP=path.join(d,'browser-tmp');process.env.TMP=process.env.TEMP;await fs.mkdir(process.env.TEMP,{recursive:true});
 const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
 try{
  const p=await b.newPage(),err=[];p.on('pageerror',e=>err.push(String(e)));await p.goto(pathToFileURL(path.join(d,v.file)).href+'#'+v.example);
  const ready=k=>p.waitForFunction(k=>document.querySelector('#chart').dataset.ready===k,k);
  const click=i=>p.evaluate(i=>{const c=document.querySelector('#chart');c.emit('plotly_click',{points:[{pointNumber:i}]});return c.data[0].z[i]},i);
  for(const [k,c] of [['pixel',v.pixel],['factbook',v.other]]){
   await p.locator('#view').selectOption(k);await ready(v.example+'|'+k+'|0');await click(48);assert.ok((await p.locator('#raw').textContent()).endsWith(c.join(', ')));
  }
  if(v.field){
   for(const k of ['g','u','a']){
    await p.locator('#view').selectOption(k);await ready(v.example+'|'+k+'|0');await p.locator('#unit').fill('17407');await p.locator('#unit').press('Tab');
    await p.waitForFunction(()=>document.querySelector('#chart').data[0].customdata.at(-1)===17407);assert.equal(await click(255),v.field[k]);
   }
   await p.locator('#whole').check();await p.waitForFunction(()=>document.querySelector('#chart').data[0].z.length===17408);
   if(v.held){await p.locator('#find').fill(v.held);await ready('empty');assert.match(await p.locator('#chart').textContent(),/未运行/)}
  }
  assert.deepEqual(err,[]);await fs.writeFile(path.join(d,'diagonal-browser.json'),JSON.stringify({errors:err,example:v.example,physical:[v.pixel,v.other],field:v.field,held:v.held}));
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
