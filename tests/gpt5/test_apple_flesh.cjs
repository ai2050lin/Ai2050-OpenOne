const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function run() {
    const dir = path.resolve(process.argv[2]);
    const view = JSON.parse(await fs.readFile(path.join(dir, 'view-check.json'), 'utf8'));
    const records = (await fs.readFile(path.join(dir,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
    const byId = new Map(records.map(r=>[r.case_id, r]));
    const queries = [
        ['PI 589062','us/1008108','APPLE.MORPHOLOGIC.04 1+3'],
        ['1952-125','uk/1952125','本登录号 White'],
        ['Sapson','uk/1992133','本登录号 Pinkish'],
        ['1976-144','uk/1976144','本登录号 Yellowish'],
        ['1947-136','uk/1947136','本登录号 Cream'],
        ['no_such_accession',null,null]
    ];
    process.env.TEMP = process.env.TMP = path.join(dir,'browser-tmp');
    await fs.mkdir(process.env.TEMP,{recursive:true});
    const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
        args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    try {
        const page=await browser.newPage();
        const errors=[];
        page.on('pageerror',err=>errors.push(String(err)));
        await page.goto(pathToFileURL(path.join(dir,view.page)).href+'#'+encodeURIComponent(view.id));
        const ready = id => document.querySelector('#fig').dataset.ready === id;
        await page.waitForFunction(ready,view.id);
        assert.equal(await page.locator('#item option').count(),records.length);
        await page.locator('#fig').evaluate(fig=>fig.emit('plotly_click',{points:[{pointNumber:0}]}));
        assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()), view.raw);
        assert.ok(view.raw[3].includes(byId.get(view.id).record.source_card.observations[0].value));
        for(const [search,id,fact] of queries) {
            await page.fill('#search',search);
            await page.waitForFunction(ready,id || 'empty');
            if (!id) {
                assert.equal(await page.locator('#raw').textContent(),'无');
                assert.equal(await page.locator('#description').textContent(),'无');
                continue;
            }
            const row = byId.get(id);
            assert.equal(row.native,null);
            assert.equal(row.model_answer,null);
            assert.equal(row.question_used,false);
            const desc=await page.locator('#description').textContent();
            assert.ok(desc.includes(fact) && desc.includes(row.question) && desc.includes('Qwen 原答、token 和神经元原值无'));
            assert.ok(await page.locator('#fig').evaluate(el=>el.data[0].type==='scatter3d'));
        }
        assert.deepEqual(errors,[]);
        await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:records.length,queries,raw:view.raw,errors}));
    } finally {
        await browser.close();
    }
}
run().catch(err=>{console.error(err);process.exitCode=1});
