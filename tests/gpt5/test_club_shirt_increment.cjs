const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const { pathToFileURL } = require('node:url');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function check() {
    const directory = path.resolve(process.argv[2]);
    const check = JSON.parse(await fs.readFile(path.join(directory, 'view-check.json'), 'utf8'));
    const rows = (await fs.readFile(path.join(directory, 'case_results.jsonl'), 'utf8')).trim().split('\n').map(line => JSON.parse(line));
    const visit = [
        ['U.C. Sampdoria', 'it/Sampdoria', '2017-05-28'],
        ['Nantes', 'fr/FC Nantes', 'Sala'],
        ['Schalke 04', 'de/FC Schalke 04', '宝蓝色'],
        ['Paris SG', 'fr/Paris Saint-Germain', '待补'],
        ['Watford', 'en/Watford FC', '未单独复查'],
        ['zzzz-missing', null, null]
    ];
    process.env.TEMP = process.env.TMP = path.join(directory, 'browser-tmp');
    await fs.mkdir(process.env.TEMP, {recursive:true});
    const browser = await chromium.launch({headless:true, executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
        args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    try {
        const page = await browser.newPage();
        const errors = [];
        page.on('pageerror', err => errors.push(String(err)));
        await page.goto(pathToFileURL(path.join(directory,check.page)).href + '#' + encodeURIComponent(check.id));
        await page.waitForFunction(id => document.querySelector('#fig').dataset.ready === id, check.id);
        assert.equal(await page.locator('#item option').count(), rows.length);
        await page.locator('#fig').evaluate(fig => fig.emit('plotly_click',{points:[{pointNumber:0}]}));
        assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()),check.raw);
        for (const [term,id,expected] of visit) {
            await page.fill('#search', term);
            await page.waitForFunction(id => document.querySelector('#fig').dataset.ready === (id || 'empty'), id);
            if (id) {
                const description = await page.locator('#description').textContent();
                assert.ok(description.includes(expected) && description.includes('Qwen 原答、token、部件和神经元原值无'));
                const record = rows.find(r => r.case_id === id);
                if (!record.selected) assert.equal(await page.locator('#fig').textContent(),'无');
            } else {
                assert.equal(await page.locator('#raw').textContent(),'无');
                assert.equal(await page.locator('#item option').count(),0);
            }
        }
        assert.deepEqual(errors,[]);
        await fs.writeFile(path.join(directory,'browser.json'),JSON.stringify({n:rows.length,raw:check.raw,queries:visit,errors}));
    } finally {
        await browser.close();
    }
}
check().catch(err => {console.error(err);process.exitCode=1;});
