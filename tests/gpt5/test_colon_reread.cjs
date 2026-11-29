const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function verify() {
    const dir = path.resolve(process.argv[2]);
    process.env.TEMP = process.env.TMP = path.join(dir, 'browser-tmp');
    await fs.mkdir(process.env.TEMP, {recursive:true});
    const meta = JSON.parse(await fs.readFile(path.join(dir,'view-check.json'),'utf8'));
    const rows = (await fs.readFile(path.join(dir,'case_results.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
    const browser = await chromium.launch({headless:true, executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
        args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    const checked=[], rawChecked=[], errors=[];
    try {
        const p = await browser.newPage();
        p.on('pageerror',e=>errors.push(String(e)));
        const fig=p.locator('#fig');
        const ready=(id,mode,src,block,filename)=>p.waitForFunction(parts=>{
            const key=document.querySelector('#fig').dataset.ready || '';
            return parts.every((v,i)=>v===null || key.split('|')[i]===String(v));
        },[id,mode,src,block,filename??null]);
        const point=(i)=>fig.evaluate((f,j)=>({type:f.data[0].type,n:f.data[0].customdata.length,p:f.data[0].customdata[j]}),i);
        const first=Object.keys(meta.samples)[0];
        await p.goto(pathToFileURL(path.join(dir,meta.page)).href+'#'+encodeURIComponent(first));
        await ready(first,'words',0,0);
        assert.equal(await p.locator('#item option').count(),rows.length);
        for(const [id,s] of Object.entries(meta.samples)) {
            const r=rows.find(v=>v.case_id===id);
            await p.selectOption('#mode','words');
            await p.fill('#search',r.noun);
            await p.selectOption('#item',id);
            await ready(id,'words',null,null);
            assert.equal(await p.locator('#prompt').textContent(),r.prompt);
            const status=await p.locator('#status').textContent();
            for(const term of ['英文冒号 (25)','技术门通过',r.target_colour,r.donor_name,r.rival_colour])assert.ok(status.includes(term));
            for(const [i,a] of ['native','noun','rotated','context','restore'].entries()){
                const v=await point(i*2);
                assert.equal(v.type,'scatter3d');
                assert.deepEqual(v.p.slice(0,3),[i,1,r.metrics[a].winner]);
                assert.ok(v.p[3].endsWith('token '+r.metrics[a].top));
            }
            await p.selectOption('#mode','head');
            for(const [src,expected] of [s.h,s.context].entries()) {
                await p.selectOption('#src',String(src));
                await ready(id,'head',src,null);
                const v=await point(23*40+17);
                assert.equal(v.n,1600);
                assert.deepEqual(v.p.slice(0,3),[23,17,expected]);
            }
            await p.selectOption('#mode','dose');
            await ready(id,'dose',1,null);
            for(const [i,z] of r.doses[23].entries())assert.deepEqual((await point(23*4+i)).p.slice(0,3),[23,i,z]);
            if(rawChecked.length<2 || id.includes('ski_boot')) {
                await p.selectOption('#mode','write');
                await p.locator('#block').fill('23');
                await p.locator('#block').dispatchEvent('change');
                await p.locator('#file').setInputFiles(path.join(dir,r.fields));
                await ready(id,'write',1,23,r.fields);
                for(const [a,z] of [s.delta,s.rotation].entries()) {
                    const v=await point(a*5120+567);
                    assert.equal(v.n,10240);assert.deepEqual(v.p.slice(0,3),[567,a,z]);
                    await fig.evaluate((f,x)=>f.emit('plotly_click',{points:[{customdata:x}]}),v.p);
                    assert.deepEqual(JSON.parse(await p.locator('#point').textContent()),v.p);
                }
                rawChecked.push(id);
            }
            checked.push(id);
        }
        await p.fill('#search','there-is-no-such-case');
        await p.waitForFunction(()=>document.querySelector('#fig').dataset.ready==='empty');
        for(const key of ['prompt','status','fig','point'])assert.equal(await p.locator('#'+key).textContent(),'无');
        assert.deepEqual(errors,[]);
        await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:rows.length,checked,rawChecked,errors,empty:true}));
        console.log(rows.length,checked.length,rawChecked.length);
    } finally {await browser.close();}
}
verify().catch(e=>{console.error(e);process.exitCode=1;});
