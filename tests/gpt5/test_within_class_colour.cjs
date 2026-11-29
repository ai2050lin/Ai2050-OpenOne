const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
(async()=>{const dir=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(dir,'validation.json'),'utf8'));
process.env.TEMP=path.join(dir,'browser-tmp');process.env.TMP=process.env.TEMP;await fs.mkdir(process.env.TEMP,{recursive:true});
const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
try{const page=await b.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));await page.goto(pathToFileURL(path.join(dir,'sibling-colour-3d.html')).href+'#'+v.example);
const ready=key=>page.waitForFunction(k=>document.getElementById('plot').dataset.ready===k,key);
await ready(v.example+'|color|0');assert.match(await page.locator('#raw').textContent(),/完整生成无/);
await page.locator('#view').selectOption('h');await ready(v.example+'|h|0');
const point=i=>page.evaluate(i=>{const p=document.getElementById('plot'),tr=p.data[0];p.emit('plotly_click',{points:[{pointNumber:i}]});return [tr.z[i],tr.z.length,tr.marker.cmax]},i);
const a=await point(127),c=await point(255);assert.equal(a[1],256);assert.deepEqual([a[0],c[0]],v.head_127);
await page.locator('#find').fill(v.peer);await ready(v.peer+'|h|0');assert.equal((await point(127))[2],a[2]);
await page.locator('#find').fill(v.example);await ready(v.example+'|h|0');await page.locator('#view').selectOption('b39');await ready(v.example+'|b39|0');
for(const [j,k] of ['G','U','A'].entries()){await page.locator('#factor').selectOption(k);await ready(v.example+'|b39|'+j);assert.equal((await point(3))[0],v.b39_last[j]);}
await page.locator('#find').fill(v.reserved);await ready('empty');assert.match(await page.locator('#detail').textContent(),/Reserved/);
await page.locator('#find').fill('nobody-xyz');await ready('empty');assert.equal(await page.locator('#plot').textContent(),'无');assert.deepEqual(errors,[]);
await fs.writeFile(path.join(dir,'browser-check.json'),JSON.stringify({sample:v.example,peer:v.peer,channel127:v.head_127,locked:a[2],B39:v.b39_last,reserved:v.reserved,errors}));}
finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
