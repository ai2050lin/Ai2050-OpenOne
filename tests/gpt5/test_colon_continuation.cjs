const assert=require('node:assert/strict');
const fs=require('node:fs/promises'),path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function test(){
    const d=path.resolve(process.argv[2]);process.env.TEMP=process.env.TMP=path.join(d,'browser-tmp');
    await fs.mkdir(process.env.TEMP,{recursive:true});
    const meta=JSON.parse(await fs.readFile(path.join(d,'view-check.json'),'utf8'));
    const all=(await fs.readFile(path.join(d,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
    const br=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    const errors=[],checked=[];
    try{
        const p=await br.newPage();p.on('pageerror',x=>errors.push(String(x)));
        const fig=p.locator('#fig'),ready=k=>p.waitForFunction(s=>document.getElementById('fig').dataset.ready===s,k);
        await p.goto(pathToFileURL(path.join(d,meta.page)).href);
        assert.equal(await p.locator('#item option').count(),all.length);
        for(const s of meta.samples){
            const r=all.find(v=>v.case_id===s.id);
            await p.selectOption('#mode','words');await p.fill('#search',r.noun);await p.selectOption('#item',r.case_id);
            for(const [i,a] of ['native','noun','rotated'].entries()){
                await p.selectOption('#arm',a);await ready([r.case_id,'words',a].join('|'));
                const t=r.arms[a];assert.equal(await p.locator('#answer').textContent(),t.raw);assert.equal(await p.locator('#prompt').textContent(),r.prompt);
                assert.ok((await p.locator('#status').textContent()).includes('冒号 ID 25'));
                assert.deepEqual(JSON.parse(await p.locator('#prefix').textContent()),[...r.input_ids,25]);
                const pts=await fig.evaluate(f=>f.data[0].customdata);
                assert.equal(pts.length,2*t.ids.length);
                for(const [j,row] of t.trace.entries()){
                    assert.deepEqual(pts[j*2],[j+1,1,row[1],row[0],t.pieces[j]]);
                    assert.deepEqual(pts[j*2+1].slice(0,4),[j+1,2,row[3],row[2]]);
                }
            }
            await p.selectOption('#mode','kv');await p.locator('#file').setInputFiles(path.join(d,r.kv_file));
            for(const [i,a] of ['native','noun','rotated'].entries())for(const fi of [0,1]){
                await p.selectOption('#arm',a);await p.selectOption('#field',String(fi));
                await ready([r.case_id,'kv',a,23,fi,r.kv_file].join('|'));
                const values=await fig.evaluate(f=>f.data[0].customdata);
                assert.equal(values.length,1024);const v=values[3*128+57];
                assert.deepEqual(v,[3,57,s.point[i][fi],23,fi?'V':'K',a]);
                await fig.evaluate((f,v)=>f.emit('plotly_click',{points:[{customdata:v}]}),v);
                assert.deepEqual(JSON.parse(await p.locator('#point').textContent()),v);
            }checked.push(s.id);
        }
        await p.fill('#search','xxx_no-such-noun');await ready('empty');
        for(const k of ['fig','status','prompt','answer','point'])assert.equal(await p.locator('#'+k).textContent(),'无');
        assert.deepEqual(errors,[]);await fs.writeFile(path.join(d,'browser.json'),JSON.stringify({cases:all.length,checked,empty:true,errors}));
        console.log(checked.length,'cases all three arms verified');
    }finally{await br.close()}
}
test().catch(e=>{console.error(e);process.exitCode=1});
