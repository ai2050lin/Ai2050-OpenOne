const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function run(){
    const dir=path.resolve(process.argv[2]);process.env.TEMP=process.env.TMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
    const meta=JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
    const rr=(await fs.readFile(path.join(dir,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
    const br=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    const checked=[],errors=[];
    try{
        const p=await br.newPage();p.on('pageerror',e=>errors.push(String(e)));const fig=p.locator('#fig');
        const ready=(...ks)=>p.waitForFunction(keys=>keys.every((v,i)=>document.querySelector('#fig').dataset.ready?.split('|')[i]===String(v)),ks);
        const point=k=>fig.evaluate((f,i)=>f.data[0].customdata[i],k);
        await p.goto(pathToFileURL(path.join(dir,meta.page)).href);assert.equal(await p.locator('#item option').count(),rr.length);
        for(const s of meta.samples){
            const r=rr.find(x=>x.case_id===s.id);await p.fill('#search',r.noun);await p.selectOption('#item',s.id);
            await p.selectOption('#mode','words');await ready(s.id,'words');
            assert.equal(await p.locator('#prompt').textContent(),r.prompt);
            assert.ok((await p.locator('#status').textContent()).includes('冒号 ID 25'));
            for(const [i,a] of ['native','noun','context','rotated','restore'].entries()){const v=await point(2*i);assert.equal(v[2],r.metrics[a].winner);assert.ok(v[3].endsWith('ID '+r.metrics[a].top));}
            await p.selectOption('#mode','dose');await p.selectOption('#arm',{index:s.arm});await p.locator('#block').fill(String(s.layer));await p.locator('#block').dispatchEvent('change');await ready(s.id,'dose',s.layer,s.arm);
            const c=r.example;for(const [j,z] of [c.tau,c.old.length,c.display_edges[0].length,c.display_edges[1].length].entries())assert.equal((await point(4*s.layer+j))[2],z);
            await p.selectOption('#mode','raw');await p.locator('#file').setInputFiles(path.join(dir,r.fields));
            for(let field=0;field<6;field++){
                await p.selectOption('#channel',String(field));await ready(s.id,'raw',s.layer,s.arm,field,r.fields);
                const v=await point(s.coordinate);assert.deepEqual(v.slice(0,3),[s.coordinate,s.layer,s.raw[field]]);
                await fig.evaluate((f,x)=>f.emit('plotly_click',{points:[{customdata:x}]}),v);assert.deepEqual(JSON.parse(await p.locator('#point').textContent()),v);
            }checked.push(s.id);
        }
        await p.fill('#search','none-such-case');await ready('empty');for(const k of ['prompt','fig','status','boundary','point'])assert.equal(await p.locator('#'+k).textContent(),'无');
        assert.deepEqual(errors,[]);await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:rr.length,checked,errors,empty:true}));console.log(checked.length,'verified');
    } finally {await br.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
