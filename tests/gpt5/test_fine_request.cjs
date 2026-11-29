const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main(){
  const d=path.resolve(process.argv[2]),read=async n=>JSON.parse(await fs.readFile(path.join(d,n),'utf8'));
  const lines=async n=>(await fs.readFile(path.join(d,n),'utf8')).trim().split('\n').map(JSON.parse);
  const [cfg,raw,cs,lex,src]=await Promise.all([read('view-check.json'),lines('readouts.jsonl'),lines('case_results.jsonl'),read('lexicon.json'),lines('forecasts.jsonl')]);
  const info=new Map(cs.map(r=>[r.case_id,r])),seen=new Map(raw.map(r=>[r.case_id,r]));
  const referenceDir=new Map(src.map(r=>[r.source,r.own])),ranges={},errors=[],checked=[];
  process.env.TEMP=process.env.TMP=path.join(d,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
  const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try{
    const p=await b.newPage();p.on('pageerror',e=>errors.push(String(e)));
    const ready=key=>p.waitForFunction(k=>document.querySelector('#fig').dataset.ready===k,key);
    await p.goto(pathToFileURL(path.join(d,cfg.page)).href+'#'+cfg.samples[0]);
    await ready([cfg.samples[0],'raw',0].join('|'));assert.equal(await p.locator('#item option').count(),raw.length);
    for(const id of cfg.samples){
      const r=seen.get(id);await p.fill('#search',r.noun);await p.selectOption('#item',id);
      for(const m of ['basic','raw','adjusted']){
        await p.selectOption('#mode',m);await p.selectOption('#term','3');await ready([id,m,3].join('|'));
        assert.equal(await p.textContent('#prompt'),r.prompt);assert.equal(await p.textContent('#answer'),r.output);
        assert.deepEqual(JSON.parse(await p.textContent('#tokens')),r.input_ids);
        const ev=JSON.parse(await p.textContent('#evidence'));assert.equal(ev.row,r.field.row);assert.deepEqual(ev.generated,r.generated_ids);
        assert.equal(ev.donor,info.get(id)?.result?.donor??null);
        const v=m==='raw'?r.measured?.fine:m==='basic'?r.basic_groups:info.get(id)?.result?.target_vector||referenceDir.get(id);
        const point=JSON.parse(await p.textContent('#point'));
        assert.equal(point.id,m==='basic'?null:lex.words[3].id);
        if(v){
          assert.ok(Math.abs(point.value-v[3])<1e-10);
          const chart=await p.locator('#fig').evaluate((fig,id)=>({coords:fig.data.find(t=>t.customdata[0][0]===id).z,range:fig.layout.scene.zaxis.range}),id);
          assert.equal(chart.coords.length,v.length);assert.ok(chart.coords.every((z,i)=>Math.abs(z-v[i])<1e-10));
          if(ranges[m])assert.deepEqual(chart.range,ranges[m]);else ranges[m]=chart.range;
          const key=await p.locator('#fig').evaluate(fig=>{const pt=fig.data[0].customdata[1];fig.emit('plotly_click',{points:[{customdata:pt}]});return pt[0]});
          await ready([key,m,1].join('|'));await p.selectOption('#item',id);
        }else{assert.equal(point.value,null);assert.match(await p.textContent('#fig'),/无/)}
      }
      checked.push(id);
    }
    await p.fill('#search','_no_such_noun_');await ready('empty');assert.equal(await p.textContent('#prompt'),'无');
    assert.deepEqual(errors,[]);await fs.writeFile(path.join(d,'browser.json'),JSON.stringify({cases:raw.length,questions:cs.length,checked,errors,empty:true,ranges}));
    console.log('Verified raw values, readouts, locked axes and missing frames:',checked.length);
  }finally{await b.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
