const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function run() {
    const dir=path.resolve(process.argv[2]);
    const view=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
    const cases=(await fs.readFile(path.join(dir,'case_results.jsonl'),'utf8')).trim().split('\n').map(s=>JSON.parse(s));
    const checks=[['Fleetwood Are','bean/harofleet','育种名'],['Lakeland','bean/agrii','同名四季豆'],
        ['2W-33-2','bean/arroyoloro','合为一项'],['Violeta','bean/violeta','purple'],
        ['Nebraska No. 1','bean/nebraskano1','种皮资料 无'],['zzzz-missing',null,null]];
    process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');
    await fs.mkdir(process.env.TEMP,{recursive:true});
    const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
        args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    try {
        const page=await browser.newPage();
        const errors=[];page.on('pageerror',e=>errors.push(String(e)));
        const ready=id=>document.querySelector('#fig').dataset.ready===id;
        await page.goto(pathToFileURL(path.join(dir,view.page)).href+'#'+encodeURIComponent(view.id));
        await page.waitForFunction(ready,view.id);
        assert.equal(await page.locator('#item option').count(),cases.length);
        await page.locator('#fig').evaluate(fig=>fig.emit('plotly_click',{points:[{pointNumber:0}]}));
        assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()),view.raw);
        for(const [term,id,fact] of checks){
            await page.fill('#search',term);
            await page.waitForFunction(ready,id||'empty');
            if(id){
                const d=await page.locator('#description').textContent();
                assert.ok(d.includes(fact)&&d.includes('Qwen 原答、token 和神经元原值无。原问题'));
                if(!cases.find(x=>x.case_id===id).colour_evidence.length)
                    assert.equal(await page.locator('#fig').textContent(),'无');
            } else assert.equal(await page.locator('#raw').textContent(),'无');
        }
        assert.deepEqual(errors,[]);
        await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:cases.length,queries:checks,raw:view.raw,errors}));
    } finally {await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
