const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function verify(){
    const dir=path.resolve(process.argv[2]);
    process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');
    await fs.mkdir(process.env.TEMP,{recursive:true});
    const records=(await fs.readFile(path.join(dir,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
    const v=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
    const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    const checked=[],errors=[];
    try{
        const p=await b.newPage();p.on('pageerror',e=>errors.push(String(e)));
        const ready=s=>document.querySelector('#fig').dataset.ready===s;
        await p.goto(pathToFileURL(path.join(dir,v.page)).href+'#'+encodeURIComponent(v.examples[0].case));
        await p.waitForFunction(ready,v.examples[0].case+'|raw');assert.equal(await p.locator('#item option').count(),records.length);
        const items=[...v.examples.map(s=>s.case),...records.filter(x=>!x.measured).slice(0,1).map(x=>x.case_id)];
        for(const key of items){
            const r=records.find(x=>x.case_id===key);
            await p.fill('#search',r.noun);await p.selectOption('#item',key);await p.selectOption('#mode','raw');
            await p.waitForFunction(ready,key+'|raw');
            assert.equal(await p.locator('#prompt').textContent(),r.prompt);
            const answer=await p.locator('#answer').textContent();
            if(r.measured){
                assert.ok(answer.includes('token 25 → '+r.second.top));assert.ok(answer.includes(JSON.stringify(':'+r.second.word)));
                const graph=await p.locator('#fig').evaluate(f=>({type:f.data[0].type,points:f.data[0].customdata}));
                assert.equal(graph.type,'scatter3d');
                const point=graph.points.find(q=>q[0]===2&&q[1]===1);assert.equal(point[2],r.second.winner);
                assert.ok(point[3].endsWith('token '+r.second.top));
                await p.locator('#fig').evaluate((f,v)=>f.emit('plotly_click',{points:[{customdata:v}]}),point);
                assert.deepEqual(JSON.parse(await p.locator('#point').textContent()),point);
                await p.selectOption('#mode','prob');await p.waitForFunction(ready,key+'|prob');
                const pp=await p.locator('#fig').evaluate(f=>f.data[0].customdata);
                assert.equal(pp.find(q=>q[0]===0&&q[1]===0)[2],r.probs[0]);
                if(r.forecast)assert.equal(pp.find(q=>q[0]===4&&q[1]===0)[2],r.forecast.p.identity[0]);
            }else{assert.ok(answer.includes('第二步无'));assert.ok(answer.includes(r.reason))}
            checked.push(key);
        }
        await p.fill('#search','absent-object-3251');await p.waitForFunction(ready,'empty');
        for(const id of ['answer','prompt','point','fig'])assert.equal(await p.locator('#'+id).textContent(),'无');
        assert.deepEqual(errors,[]);await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:records.length,checked,errors,empty:true}));
    }finally{await b.close()}
}
verify().catch(e=>{console.error(e);process.exitCode=1});
