const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const folder=path.resolve(process.argv[2]);
  const load=async n=>JSON.parse(await fs.readFile(path.join(folder,n),'utf8'));
  const cfg=await load('view-check.json'),lex=await load('lexicons.json'),rs=(await fs.readFile(path.join(folder,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
  const wi=Object.keys(lex.features);
  process.env.TMP=process.env.TEMP=path.join(folder,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  const errors=[],ranges={},checked=[];
  try {
    const p=await browser.newPage();p.on('pageerror',e=>errors.push(String(e)));
    const ready=k=>p.waitForFunction(key=>document.querySelector('#plot').dataset.ready===key,k);
    await p.goto(pathToFileURL(path.join(folder,cfg.page)).href+'#'+encodeURIComponent(cfg.samples[0]));
    await ready(cfg.samples[0]+'|lower|fine|amber');assert.equal(await p.locator('#case option').count(),520);
    for(const key of cfg.samples) {
      const r=rs.find(q=>q.case_id===key);
      await p.fill('#search',r.noun);await p.selectOption('#case',key);
      for(const [mode,g,w] of [['lower','control1','coffee'],['title','fine','amber'],['raw','fine','coffee'],['lower','control2','gold']]){
        await p.selectOption('#mode',mode);await p.selectOption('#group',g);await p.selectOption('#target',w);await ready([key,mode,g,w].join('|'));
        assert.equal(await p.textContent('#question'),r.prompt);assert.equal(await p.textContent('#answer'),r.output);
        const trace=JSON.parse(await p.textContent('#trace'));assert.deepEqual(trace.input,r.input_ids);assert.deepEqual(trace.generated,r.generated);assert.deepEqual(trace.sites,r.sites);
        if(!r.logps){assert.match(await p.textContent('#point'),/无/);continue}
        const v=JSON.parse(await p.textContent('#point')),word=lex.groups[g][lex.groups.fine.indexOf(w)];
        assert.equal(v.word,word);
        const chart=await p.locator('#plot').evaluate(el=>({zs:el.data.map(t=>t.z),range:el.layout.scene.zaxis.range}));
        assert.equal(chart.zs.length,4);if(ranges[mode])assert.deepEqual(chart.range,ranges[mode]);ranges[mode]=chart.range;
        const ix=lex.groups.fine.indexOf(w);
        const plotted=await p.locator('#plot').evaluate((el,idx)=>el.data.map(t=>t.z[idx]),ix);
        assert.ok(plotted.includes(v.value));
        if(!word){assert.match(v.reason,/无匹配/);continue}
        const f=lex.features[word];assert.deepEqual(v.token,mode==='title'?f.upper:[f.id]);
        if(mode!=='raw')assert.equal(v.value,r.logps[mode][wi.indexOf(word)]);
        else {const preserved=await p.locator('#plot').evaluate((el,j)=>el.data.find(t=>t.name==='细色词').z[j],ix);
              assert.equal(v.value,preserved);assert.equal(v.value,cfg.raw_coffee[key]);}
      }
      checked.push(key);
    }
    await p.fill('#search','___unknown___');await ready('empty');assert.equal(await p.textContent('#point'),'无');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({checked,rows:rs.length,empty:true,errors,ranges}));
    console.log('Verified',checked.length,'replays');
  } finally {await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
