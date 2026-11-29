const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function verify() {
    const dir = path.resolve(process.argv[2]);
    process.env.TEMP = process.env.TMP = path.join(dir,'browser-tmp');
    await fs.mkdir(process.env.TEMP,{recursive:true});
    const meta = JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
    const records = (await fs.readFile(path.join(dir,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
    const errors=[], checked=[];
    const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
        args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    try {
        const p=await browser.newPage();
        p.on('pageerror',e=>errors.push(String(e)));
        const ready = key=>document.querySelector('#fig').dataset.ready===key;
        const figure = p.locator('#fig');
        await p.goto(pathToFileURL(path.join(dir,meta.page)).href+'#'+encodeURIComponent(meta.samples[0].case));
        await p.waitForFunction(ready,meta.samples[0].case+'|vocab|0|0|0');
        assert.equal(await p.locator('#item option').count(),records.length);
        for(const s of meta.samples) {
            const r=records.find(x=>x.case_id===s.case);
            await p.fill('#search',r.noun);
            await p.selectOption('#item',s.case);
            await p.selectOption('#mode','vocab');
            await p.waitForFunction(key=>document.querySelector('#fig').dataset.ready.startsWith(key),s.case+'|vocab|');
            const vocab=await figure.evaluate(f=>f.data[0].customdata);
            assert.deepEqual(vocab[0].slice(0,3),[0,0,r.metrics.native.winner]);
            assert.ok(vocab[0][3].endsWith('token '+r.metrics.native.top));
            assert.equal(await p.locator('#prompt').textContent(),r.prompt);
            assert.ok((await p.locator('#status').textContent()).includes(r.eligible?'技术门通过':'技术门未过'));
            for(const [k,v] of Object.entries({mode:'kv',arm:s.arm,field:s.field,group:s.group}))await p.selectOption('#'+k,String(v));
            await p.waitForFunction(ready,[s.case,'kv',s.arm,s.field,s.group].join('|'));
            const point=await figure.evaluate((f,i)=>({type:f.data[0].type,n:f.data[0].customdata.length,p:f.data[0].customdata[i]}),(s.layer-30)*128+s.channel);
            assert.equal(point.type,'scatter3d');assert.equal(point.n,1280);
            assert.deepEqual(point.p.slice(0,3),[s.layer,s.channel,s.value]);
            await figure.evaluate((f,v)=>f.emit('plotly_click',{points:[{customdata:v}]}),point.p);
            assert.deepEqual(JSON.parse(await p.locator('#point').textContent()),point.p);
            checked.push(s);
        }
        await p.fill('#search','there-is-no-such-case');
        await p.waitForFunction(ready,'empty');
        for(const k of ['prompt','status','fig','point'])assert.equal(await p.locator('#'+k).textContent(),'无');
        assert.deepEqual(errors,[]);
        await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:records.length,checked,errors,empty:true}));
    } finally {await browser.close();}
}
verify().catch(e=>{console.error(e);process.exitCode=1;});
