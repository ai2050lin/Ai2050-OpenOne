const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main(){
 const d=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(d,'view-check.json'),'utf8'));
 process.env.TEMP=process.env.TMP=path.join(d,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
 const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
   args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
 try{
   const p=await b.newPage(),errors=[];p.on('pageerror',e=>errors.push(String(e)));
   for(const s of Object.values(v.checks)){
     await p.goto(pathToFileURL(path.join(d,v.page)).href+'#'+encodeURIComponent(s.id));
     await p.waitForFunction(id=>document.querySelector('#fig').dataset.ready===id,s.id);
     assert.equal(await p.locator('#item option').count(),v.n);
     assert.deepEqual(JSON.parse(await p.locator('#records').textContent()).record,s.record);
     assert.match(await p.locator('#description').textContent(),/模型原值无/);
     await p.locator('#fig').evaluate(e=>e.emit('plotly_click',{points:[{pointNumber:1}]}));
     assert.deepEqual(JSON.parse(await p.locator('#raw').textContent()),s.point);
   }
   await p.fill('#search','watermelon');assert.equal(await p.locator('#item option').count(),1);
   await p.fill('#search','zz-no-source-item');await p.waitForFunction(()=>document.querySelector('#fig').dataset.ready==='empty');
   assert.equal(await p.locator('#raw').textContent(),'无');assert.deepEqual(errors,[]);
   await fs.writeFile(path.join(d,'browser.json'),JSON.stringify({cases:v.n,checked:Object.keys(v.checks),errors,empty:true}));
 }finally{await b.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
