const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function test() {
    const dir=path.resolve(process.argv[2]);
    process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
    const read=async n=>JSON.parse(await fs.readFile(path.join(dir,n),'utf8'));
    const meta=await read('view-check.json'),rows=(await fs.readFile(path.join(dir,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
    const errors=[],checked=[],rawChecked=[];
    const br=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    try{
        const p=await br.newPage();p.on('pageerror',e=>errors.push(String(e)));const fig=p.locator('#fig');
        const ready=(...parts)=>p.waitForFunction(ks=>ks.every((v,i)=>v===null||document.querySelector('#fig').dataset.ready?.split('|')[i]===String(v)),parts);
        const point=i=>fig.evaluate((f,k)=>f.data[0].customdata[k],i);
        const sample=Object.keys(meta.samples)[0];
        await p.goto(pathToFileURL(path.join(dir,meta.page)).href+'#'+encodeURIComponent(sample));await ready(sample,'words');
        assert.equal(await p.locator('#item option').count(),rows.length);
        for(const [id,s] of Object.entries(meta.samples)){
            const r=rows.find(q=>q.case_id===id);
            await p.selectOption('#mode','words');await p.fill('#search',r.noun);await p.selectOption('#item',id);await ready(id,'words');
            assert.equal(await p.locator('#prompt').textContent(),r.prompt);
            const status=await p.locator('#status').textContent();
            for(const term of ['(25)',r.target_colour,r.rival_colour,r.eligible?'技术门通过':'未过门'])assert.ok(status.includes(term));
            for(const [i,a] of ['native','noun','context','rotated','restore'].entries()){const v=await point(2*i);assert.deepEqual(v.slice(0,3),[i,1,r.metrics[a].winner]);assert.ok(v[3].endsWith('ID '+r.metrics[a].top));}
            await p.selectOption('#mode','dose');await ready(id,'dose');
            assert.deepEqual((await point(23*4)).slice(0,3),[23,0,r.tau[23]]);
            for(let i=0;i<3;i++)assert.equal((await point(23*4+i+1))[2],r.doses[23][i]);
            await p.selectOption('#mode','cos');await ready(id,'cos');
            for(let i=0;i<3;i++)assert.ok(Math.abs((await point(23*3+i))[2]-s.cos[i])<2e-5);
            await p.selectOption('#mode','write');await p.locator('#block').fill('23');await p.locator('#block').dispatchEvent('change');
            await p.locator('#file').setInputFiles(path.join(dir,r.fields));
            for(const a of [0,1,2,3,4,5]){
                await p.selectOption('#arm',String(a));await ready(id,'write',23,a,r.fields);
                const v=await point(567);assert.deepEqual(v.slice(0,3),[567,23,s.raw[a]]);
                await fig.evaluate((f,x)=>f.emit('plotly_click',{points:[{customdata:x}]}),v);
                assert.deepEqual(JSON.parse(await p.locator('#point').textContent()),v);
            }
            checked.push(id);rawChecked.push(id);
        }
        if(meta.missing){
            const r=rows.find(x=>x.case_id===meta.missing);
            await p.fill('#search',r.noun);await p.selectOption('#item',r.case_id);await ready(r.case_id,'write');
            assert.ok((await p.locator('#status').textContent()).includes(r.missing[0]));
            assert.equal(await fig.textContent(),'无');assert.equal(await p.locator('#prompt').textContent(),r.prompt);
        }
        await p.fill('#search','xx-no-such-case-xx');await ready('empty');
        for(const k of ['status','prompt','fig','point'])assert.equal(await p.locator('#'+k).textContent(),'无');
        assert.deepEqual(errors,[]);
        await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:rows.length,checked,rawChecked,missing:meta.missing,empty:true,errors}));console.log(rows.length,rawChecked.length,meta.missing);
    }finally{await br.close();}
}
test().catch(e=>{console.error(e);process.exitCode=1;});
