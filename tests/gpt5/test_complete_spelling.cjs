const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function check() {
  const folder = path.resolve(process.argv[2]);
  const read = async name => JSON.parse(await fs.readFile(path.join(folder,name),'utf8'));
  const spec = await read('material.json');
  const cfg = await read('view-check.json');
  const rs = (await fs.readFile(path.join(folder,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
  process.env.TEMP = process.env.TMP = path.join(folder,'browser-tmp');
  await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser = await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  const tested=[],errors=[];let axis;
  try {
    const p=await browser.newPage();p.on('pageerror',e=>errors.push(String(e)));
    const ready=key=>p.waitForFunction(k=>document.querySelector('#fig').dataset.ready===k,key);
    await p.goto(pathToFileURL(path.join(folder,cfg.page)).href+'#'+encodeURIComponent(cfg.samples[0]));
    await ready([cfg.samples[0],'lower',spec.words[0]].join('|'));
    assert.equal(await p.locator('#item option').count(),rs.length);
    for(const key of cfg.samples){
      const r=rs.find(v=>v.case_id===key);await p.fill('#search',r.noun);await p.selectOption('#item',key);
      for(const form of ['lower','title','first','wrong']){
        for(const word of ['amber','chalk','cyan','umber','wine','silver']){
          const i=spec.words.indexOf(word),j=spec.indices.indexOf(i),orig=spec.sequences[form==='lower'?'lower':'title'][i];
          const ids=form==='first'?orig.slice(0,1):form==='wrong'&&j>=0?[orig[0],spec.wrong[j]]:orig;
          await p.selectOption('#form',form);await p.selectOption('#word',word);await ready([key,form,word].join('|'));
          const point=JSON.parse(await p.textContent('#point'));
          assert.deepEqual(point.ids,ids);assert.equal(point.score,r.scores?.[form][i]??null);
          const trace=JSON.parse(await p.textContent('#trace'));assert.deepEqual(trace.input,r.input_ids);assert.deepEqual(trace.generated,r.generated_ids);
          assert.equal(await p.textContent('#output'),r.output);assert.equal(await p.textContent('#prompt'),r.prompt);
          if(!r.scores)assert.match(await p.textContent('#missing'),/无/);
          else {
            const d=await p.locator('#fig').evaluate((el,k)=>({z:el.data[k].z,range:el.layout.scene.zaxis.range}),['lower','title','first','wrong'].indexOf(form));
            assert.deepEqual(d.z,r.scores[form]);if(axis)assert.deepEqual(axis,d.range);else axis=d.range;
            if(j>=0&&form!=='lower')assert.deepEqual(point.conditional,r.conditional[j]);
          }
        }
      }
      if(r.scores){await p.locator('#fig').evaluate(el=>el.emit('plotly_click',{points:[{customdata:['title','cyan']}]}));await ready([key,'title','cyan'].join('|'))}
      tested.push(key);
    }
    await p.fill('#search','__missing_noun__');await ready('empty');assert.equal(await p.textContent('#point'),'无');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({rows:rs.length,tested,range:axis,empty:true,errors}));
    console.log('Validated',tested.length,'cases, full and component scores, fixed range, originals and missing data.');
  } finally {await browser.close()}
}
check().catch(e=>{console.error(e);process.exitCode=1});
