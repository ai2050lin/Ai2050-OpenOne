const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const { pathToFileURL } = require('node:url');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function check() {
    const dir = path.resolve(process.argv[2]);
    const ref = JSON.parse(await fs.readFile(path.join(dir, 'view-check.json'), 'utf8'));
    process.env.TEMP = process.env.TMP = path.join(dir, 'browser-tmp');
    await fs.mkdir(process.env.TEMP, {recursive: true});
    const browser = await chromium.launch({executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
        headless: true, args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    const queries = [
        ['Fiorentina','it/ACF Fiorentina','单场袖章',true],
        ['U.C. Sampdoria','it/Sampdoria','覆盖未知',true],
        ['FC Barcelona','es/FC Barcelona','同宽',true],
        ['Watford','en/Watford FC','覆盖未知',false],
        ['zzzz-missing',null,null,false]
    ];
    try {
        const page = await browser.newPage();
        const errors = [];
        page.on('pageerror', e => errors.push(String(e)));
        await page.goto(pathToFileURL(path.join(dir, ref.page)).href+'#'+encodeURIComponent(ref.id));
        const ready = id => document.querySelector('#fig').dataset.ready === id;
        await page.waitForFunction(ready, ref.id);
        assert.equal(await page.locator('#item option').count(), 98);
        await page.locator('#fig').evaluate(el=>el.emit('plotly_click',{points:[{pointNumber:0}]}));
        assert.deepEqual(JSON.parse(await page.locator('#raw').textContent()),ref.raw);
        for (const [term,id,msg,points] of queries) {
            await page.fill('#search',term);
            await page.waitForFunction(ready,id||'empty');
            if (id) {
                const txt = await page.locator('#description').textContent();
                assert.ok(txt.includes(msg) && txt.includes('神经元原值无') && txt.includes('2018/19'));
                if (!points) assert.equal(await page.locator('#fig').textContent(),'无');
            } else {
                assert.equal(await page.locator('#raw').textContent(),'无');
                assert.equal(await page.locator('#item option').count(),0);
            }
        }
        assert.deepEqual(errors,[]);
        await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({n:98,queries,raw:ref.raw,errors}));
    } finally {
        await browser.close();
    }
}
check().catch(e=>{console.error(e);process.exitCode=1;});
