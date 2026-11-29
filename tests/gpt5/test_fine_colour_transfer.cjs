const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main() {
  const d=path.resolve(process.argv[2]), read=async n=>JSON.parse(await fs.readFile(path.join(d,n),'utf8'));
  process.env.TEMP=process.env.TMP=path.join(d,'browser-tmp');
  await fs.mkdir(process.env.TEMP,{recursive:true});
  const cfg=await read('view-check.json'), lex=await read('lexicon.json');
  const rows=(await fs.readFile(path.join(d,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
  const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  const errors=[], checked=[];
  try {
    const p=await b.newPage();p.on('pageerror',e=>errors.push(String(e)));
    const ready=key=>p.waitForFunction(k=>document.querySelector('#fig').dataset.ready===k,key);
    await p.goto(pathToFileURL(path.join(d,cfg.page)).href+'#'+cfg.samples[0]);
    await ready([cfg.samples[0],'fine',0].join('|'));
    assert.equal(await p.locator('#item option').count(),rows.length);
    for(const id of cfg.samples) {
      const r=rows.find(v=>v.case_id===id), pair=rows.filter(v=>v.noun===r.noun).sort((a,b)=>a.frame-b.frame);
      await p.fill('#search',r.noun);await p.selectOption('#item',id);
      for(const mode of ['fine','margin','own','wrong','basic_only']) {
        await p.selectOption('#mode',mode);
        const j=mode==='fine'?0:lex.words.length-1;
        await p.selectOption('#term',String(j));await ready([id,mode,j].join('|'));
        assert.equal(await p.textContent('#prompt'),r.prompt);
        assert.equal(await p.textContent('#answer'),r.free);
        assert.equal(await p.textContent('#other'),pair[1-r.frame].free);
        assert.deepEqual(JSON.parse(await p.textContent('#prefix')),r.input_ids);
        const values=v=>mode==='fine'?v.measured.fine:mode==='margin'?v.margin:v.forecast?.forecasts[mode];
        const pt=JSON.parse(await p.textContent('#point'));
        assert.equal(pt.id,lex.words[j].id);assert.equal(pt.raw,r.measured.fine[j]);assert.equal(pt.shown,values(r)?.[j]??null);
        if(values(r)){
          const z=await p.locator('#fig').evaluate(f=>f.data.map(trace=>trace.z));assert.deepEqual(z,pair.map(values));
        }else{assert.match(await p.textContent('#fig'),/无/)}
      }
      await p.selectOption('#mode','fine');await ready([id,'fine',lex.words.length-1].join('|'));
      await p.locator('#fig').evaluate(f=>f.emit('plotly_click',{points:[{customdata:f.data[0].customdata[2]}]}));
      await ready([pair[0].case_id,'fine',2].join('|'));
      checked.push(id);
    }
    await p.fill('#search','__no_matching_noun__');await ready('empty');assert.equal(await p.textContent('#prompt'),'无');
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(d,'browser.json'),JSON.stringify({cases:rows.length,checked,errors,empty:true}));
    console.log('Replay verified',checked.length,'deep-linked cases, paired values and missing forecasts.');
  }finally{await b.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
