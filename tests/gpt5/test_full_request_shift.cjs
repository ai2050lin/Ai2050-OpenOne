const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main(){
    const dir=path.resolve(process.argv[2]);
    const cfg=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
    const rows=(await fs.readFile(path.join(dir,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
    process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
    const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
        args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    const checked=[],errors=[],ranges={};
    try{
        const page=await browser.newPage();page.on('pageerror',e=>errors.push(String(e)));
        const ready=k=>page.waitForFunction(s=>document.querySelector('#fig').dataset.ready===s,k);
        const change=async(id,v)=>{await page.fill(id,String(v));await page.locator(id).dispatchEvent('change');};
        const verifyRange=async(mode,length)=>{
            const {range,n}=await page.locator('#fig').evaluate(el=>({range:el.layout.scene.zaxis.range,n:el.data[0].x.length}));
            assert.equal(n,length);if(ranges[mode])assert.deepEqual(range,ranges[mode]);ranges[mode]=range;
        };
        const first=cfg.samples[0];await page.goto(pathToFileURL(path.join(dir,cfg.page)).href+'#'+encodeURIComponent(first));
        await ready([first,'raw',rows.find(r=>r.case_id===first).first].join('|'));
        assert.equal(await page.locator('#item option').count(),88);
        for(const k of cfg.samples){
            const r=rows.find(q=>q.case_id===k),ref=cfg.checks[k];
            await page.fill('#search',r.noun);await page.selectOption('#item',k);await page.selectOption('#mode','raw');
            await page.click('#top');await ready([k,'raw',r.first].join('|'));
            assert.equal(await page.textContent('#prompt'),r.prompt);assert.equal(await page.textContent('#answer'),r.output);
            const trace=JSON.parse(await page.textContent('#trace'));assert.deepEqual(trace.input,r.input_ids);assert.deepEqual(trace.output,r.generated);
            assert.equal(JSON.parse(await page.textContent('#point')).value,ref.raw);await verifyRange('raw',65);
            await page.selectOption('#mode','forecast');
            if(ref.forecast){await change('#token',ref.forecast.first);await ready([k,'forecast',ref.forecast.first].join('|'));
                const val=JSON.parse(await page.textContent('#point')).values;assert.ok(Math.abs(val[0]-ref.forecast.truth)<1e-9 && Math.abs(val[1]-ref.forecast.own)<1e-9);
                if(ref.forecast.all){
                    assert.equal(val.length,ref.forecast.all.length);
                    val.forEach((v,i)=>assert.ok(Math.abs(v-ref.forecast.all[i])<1e-9));
                    assert.equal(trace.weight,cfg.weight);
                    assert.equal(trace.scores.mixture.top,r.calibrated.models.mixture.top);
                    assert.match(await page.textContent('#peer'),/错配/);
                }
                await verifyRange('forecast',65);
            }else{await ready([k,'forecast',r.first].join('|'));assert.match(await page.textContent('#point'),/无/);}
            await page.selectOption('#mode','field');
            for(const [layer,site,id,column] of [['after20',1,401,1],['after39',3,5119,2]]){
                await page.selectOption('#layer',layer);await page.selectOption('#site',String(site));await change('#coord',id);
                await ready([k,'field',layer,site,id].join('|'));const point=JSON.parse(await page.textContent('#point'));
                assert.equal(point.value,ref.field[layer][site][column]);assert.equal(point.token,r.input_ids[r.sites[site]]);
                await verifyRange('field',5120);
            }
            checked.push(k);
        }
        await page.fill('#search','___no_such_object___');await ready('empty');assert.equal(await page.textContent('#point'),'无');assert.deepEqual(errors,[]);
        await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({rows:rows.length,checked,ranges,errors,empty:true}));
        console.log('Verified archived question, forecast, native vocab and 5120-coordinate states on',checked.length,'cases.');
    }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
