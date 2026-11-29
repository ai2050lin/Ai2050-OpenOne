const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
(async()=>{
  const root=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(root,'validation.json'),'utf8'));
  process.env.TEMP=path.join(root,'browser-tmp');process.env.TMP=process.env.TEMP;await fs.mkdir(process.env.TEMP,{recursive:true});
  const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try{
    let samples=[];for (const prefix of ['','本机-']){
      const page=await b.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
      await page.goto(pathToFileURL(path.join(root,prefix+'标准色样与人类命名-3D.html')).href);
      const ready=k=>page.waitForFunction(n=>document.querySelector('#fig').dataset.state===n,k);
      await ready('names-'+v.first);assert.equal(await page.locator('#item option').count(),v.cases);
      await page.click('#ex');await ready('names-'+v.bad);await page.selectOption('#item',String(v.first));await ready('names-'+v.first);
      await page.selectOption('#mode','native');if(!prefix){await ready('missing');assert.ok((await page.locator('#value').textContent()).includes('原值'));await page.locator('#file').setInputFiles(path.join(root,'本机标准色样原值.json'))}
      await ready('native-'+v.first);const a=await page.evaluate(()=>{const f=document.querySelector('#fig');f.emit('plotly_click',{points:[{curveNumber:0,pointNumber:300}]});return Number(document.querySelector('#value').dataset.raw)});
      assert.equal(a,v.nm700);assert.deepEqual(errors,[]);samples.push(a);await page.close();
    }
    await fs.writeFile(path.join(root,'browser-check.json'),JSON.stringify({errors:[],views:2,nm700:samples,counter:v.bad,portable_missing:true}));
  }finally{await b.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
