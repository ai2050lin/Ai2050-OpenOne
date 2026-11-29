const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
(async () => {
 const dir=path.resolve(process.argv[2]);
 const v=JSON.parse(await fs.readFile(path.join(dir,'source-native-verification.json'),'utf8'));
 process.env.TEMP=path.join(dir,'browser-tmp');process.env.TMP=process.env.TEMP;await fs.mkdir(process.env.TEMP,{recursive:true});
 const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
 try {
  const page=await b.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
  await page.goto(pathToFileURL(path.join(dir,'flag-replay.html')).href+'#'+v.example);
  const ready=k=>page.waitForFunction(k=>document.getElementById('chart').dataset.ready===k,k);
  const point=i=>page.evaluate(i=>{const p=document.getElementById('chart'),t=p.data[0];p.emit('plotly_click',{points:[{pointNumber:i}]});return [t.z[i],t.z.length,t.marker.cmax]},i);
  await ready(v.example+'|pixel|0');assert.equal((await point(48))[1],49);
  assert.ok((await page.locator('#raw').textContent()).includes(v.raw_corner.join(', ')));
  for(const f of ['g','u','a']){
   await page.locator('#view').selectOption(f);await ready(v.example+'|'+f+'|0');
   await page.locator('#unit').fill('17407');await page.locator('#unit').press('Tab');
   await page.waitForFunction(()=>document.getElementById('chart').data?.[0]?.customdata.at(-1)===17407);
   assert.equal((await point(255))[0],v.last_unit[f]);
  }
  const lim=(await point(255))[2];await page.locator('#find').fill(v.peer);await ready(v.peer+'|a|0');assert.equal((await point(255))[2],lim);
  await page.locator('#whole').check();await page.waitForFunction(()=>document.getElementById('chart').data?.[0]?.z.length===17408);
  await page.locator('#frame').selectOption('1');await ready(v.peer+'|a|1');assert.equal((await point(17407))[2],lim);
  await page.locator('#view').selectOption('head');await ready('empty');assert.match(await page.locator('#chart').textContent(),/未采集/);
  if(v.held){await page.locator('#find').fill(v.held);await page.locator('#view').selectOption('a');await ready('empty');assert.match(await page.locator('#chart').textContent(),/未运行/);}
  await page.locator('#find').fill(v.unlinked);await page.locator('#view').selectOption('pixel');await ready('empty');assert.match(await page.locator('#chart').textContent(),/未能对应/);
  await page.locator('#find').fill('no-such-entity-zzz');await ready('empty');assert.equal(await page.locator('#chart').textContent(),'无');
  assert.deepEqual(errors,[]);await fs.writeFile(path.join(dir,'browser-check.json'),JSON.stringify({errors,example:v.example,peer:v.peer,held:v.held,whole:17408,matched_last:v.last_unit,locked:lim,rgba:v.raw_corner}));
 } finally {await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
