const fs=require('node:fs/promises');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main(){
  const base=path.resolve(process.argv[2]);
  const tmp=path.join(base,'qa-tmp');
  await fs.mkdir(tmp,{recursive:true});
  process.env.TEMP=tmp;
  process.env.TMP=tmp;
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader','--disable-background-networking']});
  const page=await browser.newPage({viewport:{width:1450,height:1010}});
  const failures=[];
  page.on('pageerror',err=>failures.push(String(err)));
  try {
    await page.goto(pathToFileURL(path.join(base,'真实物体颜色-原生3D回放.html')).href);
    await page.waitForFunction(()=>document.querySelector('#plot')?.data?.[0]?.z.length===128);
    assert.match(await page.locator('#prompt').innerText(),/strawberry/);
    assert.equal(await page.locator('#cases option').count(),3758);
    await page.locator('#query').fill('hill.n.01');
    await page.locator('#field').selectOption('cu');
    await page.waitForFunction(()=>document.querySelector('#plot')?.data?.[0]?.z.length===32);
    assert.match(await page.locator('#about').innerText(),/B29\/H14/);
    await page.locator('#cases').selectOption({label:'hill · VG-hill.n.01-1 · 问法 2'});
    await page.waitForFunction(()=>document.querySelector('#prompt').textContent.startsWith('Imagine'));
    const data=await page.evaluate(()=>{const el=document.querySelector('#plot'),p=el.data[0]; const v={x:p.x[0],y:p.y[0],z:p.z[0]};el.emit('plotly_click',{points:[v]});return v});
    assert.equal(data.x,39);
    assert.match(await page.locator('#raw').innerText(),new RegExp('原值 '+data.z));
    const effects=await page.locator('#effect tbody tr').count();
    assert.equal(effects,4);
    await page.screenshot({path:path.join(base,'山丘绿色-原生回放.png')});
    await page.locator('#query').fill('paired-hill.n.01-0-BA');
    await page.waitForFunction(()=>document.querySelector('#plot')?.data?.[0]?.z.length===32 && document.querySelector('#prompt').textContent.includes('green = B'));
    assert.match(await page.locator('#response').innerText(),/目标 B/);
    await page.locator('#query').fill('taxi');
    await page.waitForFunction(()=>document.querySelector('#raw').textContent==='无');
    await page.locator('#query').fill('no-matching-study-object');
    assert.equal(await page.locator('#cases option').count(),0);
    assert.deepEqual(failures,[]);
    await fs.writeFile(path.join(base,'browser-check.json'),JSON.stringify({cases:3758,initial:'strawberry',head:128,
      case:'VG-hill.n.01-1',actualUnits:32,firstPoint:data,effects,codeCase:'paired-hill.n.01-0-BA',emptyState:true,externalNetworkNeeded:false,errors:failures},null,2));
  }finally{await browser.close()}
}
main().catch(err=>{console.error(err);process.exitCode=1});
