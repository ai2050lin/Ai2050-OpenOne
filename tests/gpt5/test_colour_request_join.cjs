const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function verify() {
  const d=path.resolve(process.argv[2]), read=n=>fs.readFile(path.join(d,n),'utf8');
  const rows=(await read('case_results.jsonl')).trim().split(/\r?\n/).map(JSON.parse);
  const meta=JSON.parse(await read('view-check.json'));
  process.env.TMP=process.env.TEMP=path.join(d,'browser-tmp');await fs.mkdir(process.env.TMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try{
    const p=await browser.newPage(),errors=[];p.on('pageerror',e=>errors.push(String(e)));
    const ready=k=>p.waitForFunction(s=>document.querySelector('#graph').dataset.ready===s,k);
    await p.goto(pathToFileURL(path.join(d,meta.page)).href);await ready(rows[0].case_id);
    const browserRows=await p.evaluate(()=>data.records);
    assert.equal(browserRows.length,rows.length);
    for(let i=0;i<rows.length;i++){
      const a=rows[i],b=browserRows[i];for(const k of Object.keys(b))assert.deepEqual(b[k],a[k]);
      assert.deepEqual(a.tokens,a.sites.map(j=>a.input_ids[j]));
    }
    const examples=[];const sources=[...new Set(rows.map(r=>r.source))];
    for(const s of sources){const items=rows.filter(r=>r.source===s);examples.push(items[0],items.at(-1));}
    for(const [i,r] of examples.entries()){
      const field=i%2?'after39':'embed',site=i%r.sites.length,coord=i%3;
      await p.evaluate(([id,f,k,index])=>{
        document.querySelector('#case').value=index;document.querySelector('#field').value=f;document.querySelector('#coord').selectedIndex=k;
        document.querySelector('#case').dispatchEvent(new Event('change'));
      },[r.case_id,field,coord,rows.indexOf(r)]);
      await ready(r.case_id);
      assert.deepEqual(await p.locator('#graph').evaluate(e=>[e.data[0].marker.cmin,e.data[0].marker.cmax]),[-meta.scale,meta.scale]);
      await p.locator('#graph').evaluate((e,j)=>e.emit('plotly_click',{points:[{pointNumber:j}]}),site);
      const got=JSON.parse(await p.locator('#value').textContent());
      assert.deepEqual(got,{case_id:r.case_id,site:r.sites[site],token:r.tokens[site],field,coord:meta.coordinates[coord],value:r.raw[field][site][coord]});
      assert.ok((await p.locator('#details').textContent()).includes(r.prompt));
    }
    for(const name of ['ketchup','taxi',rows.at(-1).name]){
      await p.fill('#filter',name);assert.equal(await p.locator('#case option').count(),rows.filter(x=>x.name.toLowerCase()===name.toLowerCase()).length);
    }
    await p.selectOption('#field','B39 门控');await ready('missing');assert.match(await p.locator('#value').textContent(),/未归档/);
    await p.fill('#filter','qq-not-a-noun');await ready('empty');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(d,'browser.json'),JSON.stringify({rows:rows.length,clicked:examples.length,sources,lookup:true,missing:true,lockedScale:true,errors}));
  }finally{await browser.close();}
}
verify().catch(e=>{console.error(e);process.exitCode=1;});
