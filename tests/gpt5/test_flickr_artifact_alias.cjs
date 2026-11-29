const fs=require('node:fs/promises');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const folder=path.resolve(process.argv[2]);
  const v=JSON.parse(await fs.readFile(path.join(folder,'view-check.json'),'utf8'));
  const base=pathToFileURL(path.join(folder,v.page)).href;
  process.env.TMP=process.env.TEMP=path.join(folder,'browser-tmp');
  await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const p=await browser.newPage(),errors=[];
    p.on('pageerror',e=>errors.push(String(e)));
    const example=v.conflict;
    await p.goto(base+'#'+encodeURIComponent(example.id));
    await p.waitForFunction(id=>document.querySelector('#fig').dataset.ready===id,example.id);
    assert.equal(await p.locator('#item option').count(),v.n);
    const record=JSON.parse(await p.locator('#records').textContent());
    assert.deepEqual(record.observations[example.indices],example.source);
    assert.ok(example.source.colors.length>1);
    await p.locator('#fig').evaluate((fig,i)=>fig.emit('plotly_click',{points:[{pointNumber:i}]}),example.pointIndex);
    assert.deepEqual(JSON.parse(await p.locator('#raw').textContent()),example.point);
    assert.match(await p.locator('#description').textContent(),/模型原值无/);
    await p.fill('#search','bicycle');
    assert.ok(await p.locator('#item option').count()>=1);
    await p.fill('#search','');
    await p.goto(base+'#'+encodeURIComponent(v.none));
    await p.waitForFunction(id=>document.querySelector('#fig').dataset.ready===id,v.none);
    assert.match(await p.locator('#fig').textContent(),/缺直接颜色词/);
    await p.fill('#search','zz-absent-photo-entity');
    await p.waitForFunction(()=>document.querySelector('#fig').dataset.ready==='empty');
    assert.equal(await p.locator('#raw').textContent(),'无');
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({cases:v.n,example:example.id,photo:example.photo,
       chain:example.chain,raw:example.point,missing:v.none,empty:true,errors}));
  } finally {
    await browser.close();
  }
}
main().catch(e=>{console.error(e);process.exitCode=1});
