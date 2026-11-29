const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main() {
  const folder=path.resolve(process.argv[2]);
  const v=JSON.parse(await fs.readFile(path.join(folder,'view-check.json'),'utf8'));
  const dual=process.argv.includes('--dual-target');
  const norms=process.argv.includes('--reference-norms');
  const cultivar=process.argv.includes('--cultivar');
  const labels=(norms||cultivar)?JSON.parse(await fs.readFile(path.join(folder,'view-labels.json'),'utf8')):null;
  const colors='black blue brown gray green orange pink purple red white yellow'.split(' ');
  const cases=dual?new Map((await fs.readFile(path.join(folder,'case_results.jsonl'),'utf8')).trim().split(/\r?\n/).map(t=>{const r=JSON.parse(t);return [r.case_id,r]})):null;
  const url=pathToFileURL(path.join(folder,v.page)).href;
  process.env.TEMP=process.env.TMP=path.join(folder,'browser-tmp');
  await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const page=await browser.newPage(),errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    for(const s of v.checks){
      await page.goto(url+'#'+encodeURIComponent(s.id));
      await page.waitForFunction(id=>document.querySelector('#fig').dataset.ready?.startsWith(id+'/'),s.id);
      await page.selectOption('#pos',{index:s.position});await page.selectOption('#field',s.field);
      await page.waitForFunction(key=>document.querySelector('#fig').dataset.ready===key,[s.id,s.position,s.field].join('/'));
      assert.equal(await page.locator('#item option').count(),v.n);
      if(norms){
        const detail=await page.locator('#details').textContent();
        assert.ok(detail.includes(labels[s.id])&&detail.includes('原 CoDa 参照色')&&detail.includes('实例同色高评分'));
      }
      if(cultivar){
        const detail=await page.locator('#details').textContent(), expected=labels[s.id];
        assert.ok(detail.includes('品种实物参照 '+expected.reference)&&detail.includes(expected.label)&&detail.includes(JSON.stringify(expected.output)));
      }
      if(dual){
        const r=cases.get(s.id), pair=r.prediction.same[s.field+'/'+s.position];
        const pred=pair.map(v=>colors[v.indexOf(Math.max(...v))]);
        const text=await page.locator('#details').textContent();
        assert.ok(text.includes('预测人类典型色 '+pred[0]+'　预测模型答色 '+pred[1])&&text.includes(JSON.stringify(r.output)));
      }
      const trace=await page.locator('#fig').evaluate(fig=>[fig.data[0].z.length,fig.data[0].marker.cmin,fig.data[0].marker.cmax]);
      assert.deepEqual(trace,[5120,-v.scale,v.scale]);
      await page.locator('#fig').evaluate((fig,i)=>fig.emit('plotly_click',{points:[{pointNumber:i}]}),s.coordinate);
      assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()),s);
    }
    await page.fill('#find',v.name);assert.ok(await page.locator('#item option').count()>=4);
    await page.fill('#find','zz-no-request-name');await page.waitForFunction(()=>document.querySelector('#fig').dataset.ready==='empty');
    assert.equal(await page.locator('#raw').textContent(),'无');assert.deepEqual(errors,[]);
    const result={cases:v.n,checked:v.checks.length,scale:v.scale,empty:true,errors};
    if(dual) result.dualChecks=v.checks.length;
    if(norms) result.normChecks=v.checks.length;
    if(cultivar) result.cultivarChecks=v.checks.length;
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify(result));
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1});
