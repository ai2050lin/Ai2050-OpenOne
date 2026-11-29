const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function test(){
  const d=path.resolve(process.argv[2]);
  process.env.TMP=process.env.TEMP=path.join(d,'browser-tmp');
  await fs.mkdir(process.env.TMP,{recursive:true});
  const cfg=JSON.parse(await fs.readFile(path.join(d,'view-check.json'),'utf8'));
  const results=(await fs.readFile(path.join(d,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
  const protocol=JSON.parse(await fs.readFile(path.join(d,'conclusion.json'),'utf8'));
  const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  const errors=[],checked=[];
  try{
    const p=await browser.newPage();
    p.on('pageerror',e=>errors.push(String(e)));
    const ready=k=>p.waitForFunction(v=>document.querySelector('#fig').dataset.ready===v,k);
    const fig=p.locator('#fig');
    for(const id of cfg.samples){
      const r=results.find(v=>v.case_id===id);
      await p.goto(pathToFileURL(path.join(d,cfg.page)).href+'#'+encodeURIComponent(id));
      await ready([id,'native','measured'].join('|'));
      assert.equal(await p.locator('#item option').count(),results.length);
      assert.equal(await p.locator('#prompt').textContent(),r.prompt);
      assert.deepEqual(JSON.parse(await p.locator('#prefix').textContent()),[...r.input_ids,25]);
      assert.equal(await p.locator('#answer').textContent(),r.native?r.native.raw:'无（父档未留本题自然续文）');
      assert.equal(await p.locator('#human').textContent(),r.human.length?r.human.map(s=>JSON.stringify(s)).join('\n'):'无');
      for(const arm of ['native','noun','rotated','restore']){
        await p.selectOption('#arm',arm);
        const u=r.readouts[arm];
        await ready([id,arm,u?'measured':'missing'].join('|'));
        if(!u){assert.match(await fig.textContent(),/未进入分歧比较/);continue}
        const expected=u.values.flatMap((zs,g)=>zs.map((z,k)=>[protocol.colours[g],protocol.choices[g][k],z]));
        assert.deepEqual(await fig.evaluate(f=>f.data[0].customdata),expected);
        const sample=expected[7];
        await fig.evaluate((f,d)=>f.emit('plotly_click',{points:[{customdata:d}]}),sample);
        assert.deepEqual(JSON.parse(await p.locator('#point').textContent()),sample);
      }
      await p.selectOption('#arm','native');
      await ready([id,'native','measured'].join('|'));
      checked.push(id);
    }
    await p.fill('#search','no_such_object__');
    await ready('empty');
    assert.equal(await p.locator('#prompt').textContent(),'无');
    await p.fill('#search','tree house');
    assert.equal(await p.locator('#item option').count(),1);
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(d,'browser.json'),JSON.stringify({cases:results.length,checked,empty:true,errors}));
    console.log('Verified search, deep links, original values, and missing arms for',checked.length,'items');
  }finally{await browser.close()}
}
test().catch(e=>{console.error(e);process.exitCode=1});
