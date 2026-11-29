const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
(async()=>{const d=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(d,'band-validation.json'),'utf8'));process.env.TEMP=path.join(d,'browser-tmp');process.env.TMP=process.env.TEMP;await fs.mkdir(process.env.TEMP,{recursive:true});
const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
try{const p=await browser.newPage(),err=[];p.on('pageerror',e=>err.push(String(e)));await p.goto(pathToFileURL(path.join(d,v.file)).href+'#'+v.example);
const ready=x=>p.waitForFunction(x=>document.querySelector('#fig').dataset.state===x,x);
await ready(v.example+'|pixel|0');await p.evaluate(()=>document.querySelector('#fig').emit('plotly_click',{points:[{pointNumber:0}]}));assert.ok((await p.locator('#raw').textContent()).includes(v.rgba.join(', ')));
if(v.first_file){await p.selectOption('#view','a');await ready(v.example+'|a|0');assert.equal(await p.evaluate(()=>document.querySelector('#fig').data[0].z[0]),v.first_value);
const limit=()=>p.evaluate(()=>document.querySelector('#fig').data[0].marker.cmax),fixed=await limit();
await p.locator('#file').setInputFiles(path.join(d,v.first_file));await p.waitForFunction(()=>document.querySelector('#fig').data[0].z.length===17408);assert.equal(await p.evaluate(i=>document.querySelector('#fig').data[0].z[i],v.first_unit),v.first_value);
assert.equal(await limit(),fixed);await p.selectOption('#step','1');await ready(v.example+'|a|1');assert.equal(await limit(),fixed);assert.match(await p.locator('#result').textContent(),/读入位置/);assert.match(await p.locator('#result').textContent(),/预测 ".*"　#\d+/);}
if(v.original){await p.selectOption('#q',{label:v.swapped});await ready(v.example+'|a|0');const msg=await p.locator('#result').textContent();assert.ok(msg.includes('按本题指令 '+v.expected)&&msg.includes('该旗真实颜色 '+v.physical));await p.locator('#compare').click();await p.waitForFunction(id=>document.querySelector('#q').selectedOptions[0].text===id,v.original);await p.waitForFunction(n=>document.querySelector('#fig').data[0].z[0]===n,v.old_value);await p.locator('#compare').click();await p.waitForFunction(id=>document.querySelector('#q').selectedOptions[0].text===id,v.swapped);}
await p.locator('#search').fill(v.missing);await ready('empty');assert.deepEqual(err,[]);await fs.writeFile(path.join(d,'band-browser.json'),JSON.stringify({errors:err,first:v.example,rgba:v.rgba,first_value:v.first_value,full:v.first_file?17408:0,...(v.original?{baseline:v.original,both_scores:true}:{})}));
}finally{await browser.close()}})().catch(e=>{console.error(e);process.exitCode=1});
