const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE ||
    'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
    const dir = path.resolve(process.argv[2]);
    const load = async name => JSON.parse(await fs.readFile(path.join(dir,name),'utf8'));
    const cfg = await load('view-check.json');
    const spec = await load('lexicons.json');
    const rows = (await fs.readFile(path.join(dir,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
    process.env.TEMP = process.env.TMP = path.join(dir,'browser-tmp');
    await fs.mkdir(process.env.TEMP,{recursive:true});
    const browser = await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
        args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    const checked = [], errors = [], ranges = {};
    try {
        const page = await browser.newPage();
        page.on('pageerror',error => errors.push(String(error)));
        const ready = key => page.waitForFunction(value => document.querySelector('#fig').dataset.ready === value,key);
        const plotted = async (key, mode, form, group, word) => {
            for (const [selector,value] of Object.entries({mode,form,group,word})) {
                if (await page.inputValue('#'+selector) !== value) await page.selectOption('#'+selector,value);
            }
            await ready([key,mode,form,group,word].join('|'));
            return page.textContent('#point');
        };
        await page.goto(pathToFileURL(path.join(dir,cfg.page)).href+'#'+encodeURIComponent(cfg.samples[0]));
        await ready(cfg.samples[0]+'|raw|lower|fine|amber');
        assert.equal(await page.locator('#item option').count(),rows.length);
        for (const key of cfg.samples) {
            const r = rows.find(row=>row.case_id===key);
            await page.fill('#search',r.noun);
            await page.selectOption('#item',key);
            const raw = await plotted(key,'raw','lower','fine','silver');
            assert.equal(await page.textContent('#prompt'),r.prompt);
            assert.equal(await page.textContent('#answer'),r.output);
            const trace = JSON.parse(await page.textContent('#trace'));
            assert.deepEqual(trace.input,r.input_ids); assert.deepEqual(trace.output,r.generated);
            assert.equal(trace.readout_token,r.input_ids.at(-1));
            if (r.logps) {
                assert.deepEqual(JSON.parse(raw),{word:'silver',token:[spec.features.silver.id],value:cfg.anchors[key]});
                assert.match(await plotted(key,'raw','title','fine','amber'),/无/);
                const lp = JSON.parse(await plotted(key,'logp','lower','fine','silver'));
                assert.ok(Number.isFinite(lp.value) && lp.value<=0);
            } else assert.match(raw,/无/);
            for (const mode of ['profiles','contributions']) {
                for (const [form,group] of [['lower','fine'],['title','control2']]) {
                    const actual = await plotted(key,mode,form,group,'silver');
                    if (!r.metrics?.[form]) {assert.match(actual,/无/); continue;}
                    const metric = r.metrics[form][group];
                    const index = metric.words.indexOf(spec.groups[group][spec.groups.fine.indexOf('silver')]);
                    const value = JSON.parse(actual);
                    assert.equal(value.gain,metric.gain); assert.equal(value.contribution,metric.word_contributions[index]);
                    const fig = await page.locator('#fig').evaluate(el=>({range:el.layout.scene.zaxis.range,z:el.data.map(x=>x.z)}));
                    if (ranges[mode]) assert.deepEqual(fig.range,ranges[mode]);
                    ranges[mode]=fig.range;
                    if (mode==='profiles') assert.deepEqual(fig.z,[metric.request,metric.reference,metric.peer_reference]);
                    else assert.deepEqual(fig.z,['fine','control1','control2','control3'].map(g=>r.metrics[form][g].word_contributions));
                }
            }
            checked.push(key);
        }
        await page.fill('#search','___no_such_object___'); await ready('empty');
        assert.equal(await page.textContent('#point'),'无'); assert.deepEqual(errors,[]);
        await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({checked,rows:rows.length,empty:true,errors,ranges}));
        console.log('Verified native readings, paired effects and empty states for',checked.length,'cases.');
    } finally {await browser.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
