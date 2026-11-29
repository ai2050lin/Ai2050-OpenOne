const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function run() {
  const [work, out] = process.argv.slice(2).map(v => path.resolve(v));
  process.env.TMP = process.env.TEMP = path.join(out, 'qa-tmp');
  await fs.mkdir(process.env.TMP, {recursive:true});
  const browser = await chromium.launch({headless:true, executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try {
    const page=await browser.newPage(); const errors=[];page.on('pageerror',e=>errors.push(String(e)));
    await page.goto(pathToFileURL(path.join(work,'mineral-3d.html')).href);
    const cases=await page.locator('#sample option').count();
    const rows=(await fs.readFile(path.join(work,'case_results.jsonl'),'utf8')).trim().split(/\r?\n/).map(JSON.parse);
    assert.equal(cases,rows.length);
    const sources=[rows.find(r=>r.mode==='original'&&r.eos===false),rows.find(r=>r.mode==='form'&&r.eos)];
    assert.ok(sources.every(Boolean)); const seen=[];const limits={};
    for(const row of sources){
      await page.locator('#sample').selectOption({label:row.case_id});
      const detail=await page.locator('#detail').textContent();
      assert.ok(detail.includes(row.input)&&detail.includes(row.output)&&detail.includes(row.eos?'自然结束':'截断'));
      for(const step of new Set([1,2,row.generated_ids.length])){
        await page.locator('#step').fill(String(step));await page.locator('#step').dispatchEvent('change');
        for(const field of ['G','U','A']){
          await page.locator('#field').selectOption(field);
          await page.waitForFunction(field=>document.querySelector('#plot').layout?.scene?.zaxis?.title?.text===field,field);
          const observation=await page.evaluate(()=>{
            const p=document.querySelector('#plot'),tr=p.data[0],i=tr.y.indexOf(5556);
            p.emit('plotly_click',{points:[{customdata:5556}]});
            return {value:tr.z[i],limit:tr.marker.cmax,size:tr.z.length};
          });
          const raw=await page.locator('#raw').textContent();
          assert.ok(raw.includes('单元 5556')&&raw.includes('预测 token '+row.generated_ids[step-1]));
          assert.equal(observation.size,52); if(field in limits)assert.equal(limits[field],observation.limit);
          limits[field]=observation.limit;seen.push({id:row.case_id,step,field,...observation});
        }
      }
    }
    assert.deepEqual(errors,[]);await fs.writeFile(path.join(out,'browser-check.json'),JSON.stringify({cases,seen,limits,errors}));
  }finally{await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
