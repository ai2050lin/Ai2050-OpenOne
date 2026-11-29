const fs=require('node:fs/promises');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||
    'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function run(){
    const [work,out]=process.argv.slice(2).map(i=>path.resolve(i));
    process.env.TEMP=path.join(out,'qa-tmp');process.env.TMP=process.env.TEMP;
    await fs.mkdir(process.env.TEMP,{recursive:true});
    const rows=(await fs.readFile(path.join(work,'case_results.jsonl'),'utf8')).trim().split(/\r?\n/).map(JSON.parse);
    const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
        args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    try{
        const page=await browser.newPage();const errors=[];
        page.on('pageerror',e=>errors.push(String(e)));
        await page.goto(pathToFileURL(path.join(work,'overlap-3d.html')).href);
        assert.equal(await page.locator('#obj option').count(),rows.length);
        const sample=rows.find(r=>r.restored&&r.arms.shared.top!==r.top)||rows.find(r=>r.restored);
        const mineral=rows.find(r=>r.stage==='mineral'&&r.correct===false)||rows.find(r=>r.stage==='mineral')||
            rows.find(r=>r.case_id!==sample.case_id&&r.expected!==sample.expected);
        const tests=[];
        for(const r of [sample,mineral]){
            await page.locator('#find').fill(r.case_id);
            assert.equal(await page.locator('#source').innerText(),r.input);
            const read={id:r.case_id};
            for(const f of ['a','g','u']){
                await page.locator('#field').selectOption(f);
                if(f!=='a'&&r.stage==='historical'){
                    assert.match(await page.locator('#plot').innerText(),/父归档只保留了乘积 A/);continue;
                }
                await page.waitForFunction(f=>{let p=document.querySelector('#plot');return p.data?.length===3&&
                    [p.layout.scene.zaxis.title,p.layout.scene.zaxis.title?.text].includes(f.toUpperCase())},f);
                read[f]=await page.evaluate(()=>{
                    const p=document.querySelector('#plot');const tr=p.data.find(t=>t.y.includes(5556));const i=tr.y.indexOf(5556);
                    const point={x:tr.x[i],y:tr.y[i],z:tr.z[i]};p.emit('plotly_click',{points:[point]});
                    return {raw:point.z,limit:tr.marker.cmax,count:p.data.map(t=>t.y.length).reduce((a,b)=>a+b,0)};
                });
                assert.equal(read[f].count,52);
                assert.match(await page.locator('#raw').innerText(),/B39\/U5556/);
            }
            if(r.restored){
                await page.locator('#arm').selectOption('shared');
                assert.ok((await page.locator('#metric').innerText()).includes(r.arms.shared.T.toFixed(3)));
            }else assert.match(await page.locator('#meta').innerText(),/干预缺测/);
            tests.push(read);
        }
        assert.equal(tests[0].a.limit,tests[1].a.limit);
        await page.locator('#find').fill('absent-case');assert.equal(await page.locator('#plot').innerText(),'无');
        assert.deepEqual(errors,[]);
        await fs.writeFile(path.join(out,'browser-check.json'),JSON.stringify({cases:rows.length,tests,locked:true,errors}));
    }finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});
