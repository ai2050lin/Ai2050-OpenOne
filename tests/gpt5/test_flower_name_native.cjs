const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict'),{pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
(async()=>{const w=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(w,'reserve-validation.json'),'utf8'));
 process.env.TEMP=path.join(w,'reserve-browser-tmp');process.env.TMP=process.env.TEMP;await fs.mkdir(process.env.TEMP,{recursive:true});
 const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
 try{const page=await b.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
 await page.goto(pathToFileURL(path.join(w,'reserve-3d.html')).href+'#'+encodeURIComponent(v.case));
 const ready=s=>page.waitForFunction(s=>document.getElementById('plot').dataset.ready===s,s);
 const click=key=>page.evaluate(key=>{const p=document.getElementById('plot'),j=p.data[0].customdata.indexOf(key);if(j<0)throw Error(key);p.emit('plotly_click',{points:[{pointNumber:j}]});return p.data[0].z[j]},key);
 if(v.edits){await ready(v.case+'|margin');assert.equal(await click('genus'),v.genus_margin);await page.selectOption('#view','source');await ready(v.case+'|source');assert.equal(await click('通道 127'),v.channel);}
 else{await ready('empty');assert.match(await page.locator('#plot').textContent(),/未过/);}
 await page.selectOption('#view','a');await ready(v.case+'|a');await page.fill('#unit','17407');await page.locator('#unit').press('Tab');
 await page.waitForFunction(()=>document.getElementById('plot').data[0].customdata.at(-1)==='B39 单元 17407');assert.equal(await click('B39 单元 17407'),v.unit);
 if(v.no){await page.fill('#search',v.no);await page.selectOption('#view','margin');await ready('empty');assert.match(await page.locator('#plot').textContent(),/对照|未过/);}
 assert.deepEqual(errors,[]);await fs.writeFile(path.join(w,'reserve-browser.json'),JSON.stringify({errors,case:v.case,channel:v.channel,unit:v.unit,margin:v.genus_margin,missing:v.no}));
 }finally{await b.close()}})().catch(e=>{console.error(e);process.exitCode=1});
