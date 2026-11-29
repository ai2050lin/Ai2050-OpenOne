const fs=require('node:fs/promises'),path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main(){
    const dir=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(dir,'path-validation.json'),'utf8'));
    if(!v.executed)return;
    process.env.TEMP=path.join(dir,'browser-tmp');process.env.TMP=process.env.TEMP;await fs.mkdir(process.env.TEMP,{recursive:true});
    const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    try {
        const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
        await page.goto(pathToFileURL(path.join(dir,'held-path-3d.html')).href);
        await page.waitForFunction(n=>Number(document.querySelector('#plot').dataset.total)===n,v.executed);
        await page.locator('#search').fill(v.example);
        await page.waitForFunction(()=>document.querySelector('#plot').dataset.total==='1');
        const point=()=>page.evaluate(()=>{const p=document.querySelector('#plot'),t=p.data[0];
            p.emit('plotly_click',{points:[{pointNumber:0}]});return {x:t.x[0],y:t.y[0],z:t.z[0],c:t.marker.cmax}});
        const a=await point();
        assert.deepEqual({x:a.x,y:a.y,z:a.z},v.sample);
        for(const arm of ['native','G','U','GU','GU_control','bypass','remaining','restore']){
            await page.locator('#arm').selectOption(arm);await page.waitForFunction(k=>document.querySelector('#plot').dataset.arm===k,arm);
            const b=await point();assert.equal(a.c,b.c);assert.equal(a.x,b.x);assert.equal(a.y,b.y);
            assert.ok((await page.locator('#raw').innerText()).includes('原生 G/U/A'));
        }
        await page.locator('#search').fill('absent-plant-99999');assert.equal(await page.locator('#plot').innerText(),'无');assert.deepEqual(errors,[]);
        await fs.writeFile(path.join(dir,'path-browser.json'),JSON.stringify({questions:v.executed,example:v.example,point:a,errors}));
    }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
