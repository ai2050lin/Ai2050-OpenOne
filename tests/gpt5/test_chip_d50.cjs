const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
(async()=>{
  const dir=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(dir,'validation.json'),'utf8'));
  process.env.TEMP=path.join(dir,'browser-tmp');process.env.TMP=process.env.TEMP;await fs.mkdir(process.env.TEMP,{recursive:true});
  const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try{for(const pre of ['','本机-']){
    const p=await b.newPage(),err=[];p.on('pageerror',e=>err.push(String(e)));
    await p.goto(pathToFileURL(path.join(dir,pre+'标准观察者与未见色卡-3D.html')).href);
    const ready=k=>p.waitForFunction(k=>document.querySelector('#fig').dataset.state===k,k);
    await ready('lab-'+v.first);assert.deepEqual((await p.locator('#value').getAttribute('data-raw')).split(',').map(Number),v.lab);
    await p.click('#counter');await ready('lab-'+v.counter);assert.ok((await p.locator('#note').textContent()).includes('orange 15'));
    await p.selectOption('#item',String(v.first));await ready('lab-'+v.first);await p.selectOption('#mode','spectrum');
    if(!pre){await ready('missing');await p.locator('#file').setInputFiles(path.join(dir,'本机互补色卡原值.json'))}
    await ready('spectrum-'+v.first);const raw=await p.evaluate(()=>{const f=document.querySelector('#fig');f.emit('plotly_click',{points:[{curveNumber:0,pointNumber:400}]});return Number(document.querySelector('#value').dataset.raw)});
    assert.equal(raw,v.wave780);assert.deepEqual(err,[]);await p.close();
  }
  await fs.writeFile(path.join(dir,'browser-check.json'),JSON.stringify({views:2,errors:[],checked_lab:v.lab,checked_780:v.wave780,counter:v.counter,missing:true}));
  }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
