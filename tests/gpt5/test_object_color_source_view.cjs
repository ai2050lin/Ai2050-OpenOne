const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE ||
    'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
    const folder = path.resolve(process.argv[2]);
    const out = path.resolve(process.argv[3]);
    process.env.TEMP = path.join(out, 'qa-tmp');
    process.env.TMP = process.env.TEMP;
    await fs.mkdir(process.env.TEMP, {recursive: true});
    const browser = await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
        args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    try {
        const page = await browser.newPage({viewport:{width:1200,height:850}});
        const errors = [];
        page.on('pageerror', e => errors.push(String(e)));
        const replay = process.argv[4] || path.join(out, 'object-source-3d-reviewed.html');
        const expectedCount = Number(process.argv[5] || 33);
        const selectedUnit = Number(process.argv[6] || 16269);
        await page.goto(pathToFileURL(path.resolve(replay)).href);
        try {
            await page.waitForFunction(count => document.querySelector('#plot')?.data?.[0]?.z.length===count,expectedCount,{timeout:8000});
        } catch(error) {
            console.error(JSON.stringify({errors,diagnostic:await page.evaluate(()=>({plotly:typeof Plotly,
                options:document.querySelector('#case')?.length,raw:document.querySelector('#raw')?.textContent,
                z:document.querySelector('#plot')?.data?.[0]?.z?.length,markup:document.querySelector('#plot')?.innerHTML.slice(0,120)}))}));
            throw error;
        }
        const cases = await page.locator('#case option').count();
        const file = await fs.readFile(path.join(folder, 'case_results.jsonl'), 'utf8');
        const rawRows = file.trim().split(/\r?\n/).map(x=>JSON.parse(x));
        const sample = rawRows.find(x=>x.card==='opposite' && x.correct===false) || rawRows.find(x=>x.correct===false) || rawRows[0];
        assert.equal(cases,rawRows.length);
        await page.locator('#search').fill(sample.case_id);
        const chart = () => page.evaluate(unit=>{const p=document.querySelector('#plot'),trace=p.data[0];
            const j=trace.y.indexOf(unit);const point={x:trace.x[j],y:trace.y[j],z:trace.z[j]};
            p.emit('plotly_click',{points:[point]});return {point,limit:trace.marker.cmax}},selectedUnit);
        const points = {};
        for (const field of ['g','u','a']) {
            await page.locator('#field').selectOption(field);
            await page.waitForFunction(f=>document.querySelector('#plot').layout.scene.zaxis.title===f.toUpperCase() ||
                document.querySelector('#plot').layout.scene.zaxis.title?.text===f.toUpperCase(),field);
            points[field] = await chart();
            assert.ok((await page.locator('#raw').innerText()).includes('B39/U'+selectedUnit));
        }
        assert.equal(await page.locator('#prompt').innerText(),sample.input);
        assert.ok((await page.locator('#status').innerText()).includes(JSON.stringify(sample.output)));
        await page.locator('#search').fill(rawRows[1].case_id);
        assert.equal((await chart()).limit,points.a.limit);
        const missing = rawRows.find(r=>r.missing);
        if(missing){await page.locator('#search').fill(missing.case_id);assert.equal(await page.locator('#plot').innerText(),missing.missing)}
        await page.locator('#search').fill('unknown-case-id');
        assert.equal(await page.locator('#plot').innerText(),'无');
        assert.deepEqual(errors,[]);
        await fs.writeFile(path.join(out,'browser-check.json'),JSON.stringify({cases,sample:sample.case_id,points,missing:missing?.case_id,
            readout:'last prompt token',locked:true,errors},null,2));
    } finally {await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
