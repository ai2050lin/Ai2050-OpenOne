const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const work=path.resolve(process.argv[2]), out=path.resolve(process.argv[3]);
  process.env.TEMP=path.join(out,'browser-tmp'); process.env.TMP=process.env.TEMP;
  await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const page=await browser.newPage({viewport:{width:1180,height:750}}),errors=[];
    page.on('pageerror', e=>errors.push(String(e)));
    await page.goto(pathToFileURL(path.join(work,'paired-state-3d.html')).href);
    const total=await page.locator('#case option').count();
    const verify=async (obj,field,mode,n,unit=5556)=>{
      await page.waitForFunction(key=>document.querySelector('#chart').dataset.current===key,
        [obj,field,mode,n,unit].join('|'), {timeout:15000});
      return await page.evaluate(({n,unit})=>{
        const plot=document.querySelector('#chart');
        const t=plot.data[0],r=plot.data[1];
        if(t.z.length!==n||r.z.length!==n)throw Error('wrong number of units');
        const i=t.x.indexOf(unit);if(i<0)throw Error('missing unit');
        const p={x:unit,y:1,z:r.z[i]};plot.emit('plotly_click',{points:[p]});
        return {early:t.z[i],late:r.z[i],limit:t.marker.cmax,unit};
      },{n,unit});
    };
    await page.locator('#search').fill('Bartlett');
    const group=await verify('CALPEAR:Bartlett',2,'group',32);
    await page.locator('#mode').selectOption('all');
    const full=await verify('CALPEAR:Bartlett',2,'all',17408);
    assert.deepEqual(group,full);
    await page.locator('#mode').selectOption('one');await verify('CALPEAR:Bartlett',2,'one',1);
    await page.locator('#unit').fill('17407');await page.locator('#unit').press('Tab');
    const native={};
    for(const i of [0,1,2]){
      await page.locator('#field').selectOption(String(i));native[i]=await verify('CALPEAR:Bartlett',i,'one',1,17407);
    }
    await page.locator('#search').fill('Bosc');
    const other=await verify('CALPEAR:Bosc',2,'one',1,17407);
    assert.equal(other.limit,full.limit);
    assert.ok((await page.locator('#raw').innerText()).includes('B39/U17407'));
    const missing=await page.evaluate(()=>JSON.parse(document.querySelector('#data').textContent).groups.find(r=>r.rows[0].miss)?.obj);
    if(missing){await page.locator('#search').fill(missing);assert.ok((await page.locator('#chart').innerText()).includes('未运行'))}
    await page.locator('#search').fill('no-such-case');assert.equal(await page.locator('#chart').innerText(),'无');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(out,'paired-browser.json'),JSON.stringify({total,group,full,native,other,missing,errors}));
  } finally {await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
