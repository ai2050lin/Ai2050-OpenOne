const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function run() {
    const dir = path.resolve(process.argv[2]);
    const view = JSON.parse(await fs.readFile(path.join(dir, 'view-check.json'), 'utf8'));
    const records = (await fs.readFile(path.join(dir, 'case_results.jsonl'), 'utf8')).trim().split('\n').map(JSON.parse);
    const byId = new Map(records.map(row => [row.case_id, row]));
    const queries = [
        ['PI 588941', 'freshcut/jonagold', '切开即刻，人评 yellow'],
        ['freshcut/indo', 'freshcut/indo', '果肉索引 White'],
        ['freshcut/goldendelicious', 'freshcut/goldendelicious', '12.73556'],
        ['freshcut/nagafu12', 'freshcut/nagafu12', 'T0 基本色无'],
        ['freshcut/mondialgala', 'freshcut/mondialgala', '意大利 5 个果实'],
        ['freshcut/crispin', 'freshcut/crispin', '剔除，原人评保留'],
        ['no_such_fresh_cut_observation', null, null]
    ];
    process.env.TEMP = process.env.TMP = path.join(dir, 'browser-tmp');
    await fs.mkdir(process.env.TEMP, {recursive: true});
    const browser = await chromium.launch({headless: true, executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
        args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-background-networking']});
    try {
        const page = await browser.newPage();
        const errors = [];
        page.on('pageerror', error => errors.push(String(error)));
        const ready = id => document.querySelector('#fig').dataset.ready === id;
        await page.goto(pathToFileURL(path.join(dir, view.page)).href + '#' + encodeURIComponent(view.id));
        await page.waitForFunction(ready, view.id);
        assert.equal(await page.locator('#item option').count(), 179);
        assert.equal(records.length, 179);
        await page.locator('#fig').evaluate(fig => fig.emit('plotly_click', {points: [{pointNumber: 0}]}));
        assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()), view.raw);
        assert.ok(view.raw[3].includes(byId.get(view.id).observations.cn[0].T0_author_label));
        for (const [term, id, fact] of queries) {
            await page.fill('#search', term);
            await page.waitForFunction(ready, id || 'empty');
            if (!id) {
                for (const key of ['#raw', '#description', '#fig']) assert.equal(await page.locator(key).textContent(), '无');
                continue;
            }
            const row = byId.get(id);
            assert.equal(row.native, null);
            assert.equal(row.model_answer, null);
            assert.equal(row.question_used, false);
            const desc = await page.locator('#description').textContent();
            assert.ok(desc.includes(fact), id + ' missing ' + fact);
            assert.ok(desc.includes(row.question) && desc.includes('Qwen 原答、token 和神经元原值无'));
            assert.ok(await page.locator('#fig').evaluate(fig => fig.data[0].type === 'scatter3d'));
        }
        assert.deepEqual(errors, []);
        await fs.writeFile(path.join(dir, 'browser.json'), JSON.stringify({cases: records.length, queries, raw: view.raw, errors}));
    } finally {
        await browser.close();
    }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
