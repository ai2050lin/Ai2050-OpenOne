const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function verify() {
    const dir = path.resolve(process.argv[2]);
    process.env.TEMP = process.env.TMP = path.join(dir,'browser-tmp');
    await fs.mkdir(process.env.TEMP,{recursive:true});
    const records = (await fs.readFile(path.join(dir,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
    const meta=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
    const errors=[], checked=[];
    const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,
        args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    try {
        const page=await browser.newPage();
        page.on('pageerror',error=>errors.push(String(error)));
        const ready = key => document.querySelector('#fig').dataset.ready===key;
        const rows=records.filter(r=>meta.examples.includes(r.case_id));
        assert.equal(rows.length,4);
        await page.goto(pathToFileURL(path.join(dir,meta.page)).href+'#'+encodeURIComponent(rows[0].case_id));
        await page.waitForFunction(ready,rows[0].case_id+'|native/unit|words');
        assert.equal(await page.locator('#case option').count(),78);
        for (const row of rows) {
            await page.fill('#search',row.noun);
            await page.selectOption('#case',row.case_id);
            for (const arm of ['native/native','native/unit','native/unit_ctrl','dose/shared']) {
                await page.selectOption('#arm',arm);
                await page.selectOption('#mode','words');
                await page.waitForFunction(ready,row.case_id+'|'+arm+'|words');
                const real=row.arms[arm], branch=row.branches[real.branch];
                assert.equal(await page.locator('#answer').textContent(),branch.text);
                assert.equal(await page.locator('#prompt').textContent(),row.prompt);
                const data=await page.locator('#fig').evaluate(f=>({type:f.data[0].type,points:f.data[0].customdata}));
                assert.equal(data.type,'scatter3d');
                assert.equal(data.points.length,2*branch.ids.length);
                const at=Math.min(2,branch.ids.length-1);
                const point=data.points[2*at];
                assert.ok(point[3].endsWith(' · token '+branch.ids[at]));
                assert.equal(point[2], at ? branch.steps[at-1][1] : real.logit);
                await page.locator('#fig').evaluate((f,p)=>f.emit('plotly_click',{points:[{customdata:p}]}),point);
                assert.deepEqual(JSON.parse(await page.locator('#point').textContent()),point);
                checked.push([row.case_id,arm,branch.first,at+1,point[2]]);
            }
            await page.selectOption('#mode','units');
            await page.waitForFunction(ready,row.case_id+'|dose/shared|units');
            const points=await page.locator('#fig').evaluate(f=>f.data[0].customdata);
            assert.equal(points.length,96);
            assert.deepEqual(points[2].slice(0,3),[row.units[0][0],2,row.units[0][3]]);
        }
        await page.selectOption('#mode','words');
        await page.selectOption('#arm','excluded/head');
        await page.waitForFunction(ready,rows[rows.length-1].case_id+'|excluded/head|words');
        assert.ok((await page.locator('#info').textContent()).includes('逐词续文无'));
        assert.equal(await page.locator('#fig').textContent(),'无');
        await page.fill('#search','no-such-study-case');
        await page.waitForFunction(ready,'empty');
        for(const id of ['prompt','answer','point','fig'])assert.equal(await page.locator('#'+id).textContent(),'无');
        assert.deepEqual(errors,[]);
        await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:records.length,checked,errors,original_fields:4,empty:true}));
    } finally {await browser.close();}
}
verify().catch(err=>{console.error(err);process.exitCode=1});
