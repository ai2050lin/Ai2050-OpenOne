const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main(){
  const w=path.resolve(process.argv[2]),load=async n=>JSON.parse(await fs.readFile(path.join(w,n),'utf8'));
  const v=await load('view-check.json'),labels=await load('view-labels.json'),url=pathToFileURL(path.join(w,v.page)).href;
  process.env.TEMP=process.env.TMP=path.join(w,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try{
    const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
    for(const c of v.checks){
      await page.goto(url+'#'+encodeURIComponent(c.id));
      await page.waitForFunction(id=>document.querySelector('#fig').dataset.ready?.startsWith(id+'/'),c.id);
      await page.selectOption('#pos',{index:c.position});await page.selectOption('#field',c.field);
      await page.waitForFunction(key=>document.querySelector('#fig').dataset.ready===key,[c.id,c.position,c.field].join('/'));
      assert.equal(await page.locator('#item option').count(),14);
      const detail=await page.locator('#details').textContent(),lbl=labels[c.id];
      assert.ok(detail.includes('登记作物 '+lbl.reference)&&detail.includes(JSON.stringify(lbl.output))&&detail.includes(lbl.label));
      const trace=await page.locator('#fig').evaluate(f=>[f.data[0].z.length,f.data[0].marker.cmin,f.data[0].marker.cmax]);
      assert.deepEqual(trace,[5120,-v.scale,v.scale]);
      await page.locator('#fig').evaluate((f,i)=>f.emit('plotly_click',{points:[{pointNumber:i}]}),c.coordinate);
      assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()),c);
    }
    await page.selectOption('#pos',{index:0});
    await page.waitForFunction(()=>document.querySelector('#fig').dataset.ready?.includes('/0/'));
    await page.goto(url+'#identity%2Fblank');await page.waitForFunction(()=>document.querySelector('#fig').dataset.ready?.startsWith('identity/blank/'));
    await page.selectOption('#pos',{index:1});await page.waitForFunction(()=>document.querySelector('#fig').dataset.ready==='no-name');
    assert.ok((await page.locator('#details').textContent()).includes('没有名称 token'));
    assert.equal(await page.locator('#raw').textContent(),'无');
    await page.fill('#find','Magic Molly');assert.equal(await page.locator('#item option').count(),1);
    await page.waitForFunction(()=>document.querySelector('#fig').dataset.ready?.startsWith('identity/molly/'));
    await page.fill('#find','no-such-replay-932');await page.waitForFunction(()=>document.querySelector('#fig').dataset.ready==='empty');
    assert.equal(await page.locator('#raw').textContent(),'无');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(w,'browser.json'),JSON.stringify({cases:v.n,checked:v.checks.length,scale:v.scale,empty:true,blankNameHidden:true,errors}));
  } finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1});
