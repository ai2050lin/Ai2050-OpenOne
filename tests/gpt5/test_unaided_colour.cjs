const fs=require('node:fs/promises'), path=require('node:path'), assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main() {
  const d=path.resolve(process.argv[2]);
  const v=JSON.parse(await fs.readFile(path.join(d,'view-check.json'),'utf8'));
  process.env.TEMP=process.env.TMP=path.join(d,'browser-tmp');
  await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser=await chromium.launch({headless:true, executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const p=await browser.newPage(),errors=[],base=pathToFileURL(path.join(d,v.page)).href;
    p.on('pageerror',e=>errors.push(String(e)));
    for(const item of Object.values(v.checks)) {
      await p.goto(base+'#'+encodeURIComponent(item.id));
      await p.waitForFunction(id=>document.querySelector('#fig').dataset.ready.startsWith(id+'/'),item.id);
      assert.equal(await p.locator('#item option').count(),v.items);
      for(const [k,value] of Object.entries(item.values)){
        await p.selectOption('#field',k);
        await p.waitForFunction(key=>document.querySelector('#fig').dataset.ready===key,item.id+'/'+k);
        assert.equal(await p.locator('#fig').evaluate(fig=>fig.data[0].z.length),5120);
        await p.locator('#fig').evaluate((fig,index)=>fig.emit('plotly_click',{points:[{pointNumber:index}]}),item.coordinate);
        assert.deepEqual(JSON.parse(await p.locator('#raw').textContent()),{case:item.id,token:item.token,field:k,coordinate:item.coordinate,value});
      }
    }
    const sample=Object.values(v.checks)[0];
    await p.fill('#find',sample.name);
    assert.ok(await p.locator('#item option').count()>=2);
    await p.fill('#find','no-such-object-xyz');
    await p.waitForFunction(()=>document.querySelector('#fig').dataset.ready==='empty');
    assert.equal(await p.locator('#raw').textContent(),'无');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(d,'browser.json'),JSON.stringify({prompts:v.items,tests:v.checks,width:5120,empty:true,errors}));
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1});
