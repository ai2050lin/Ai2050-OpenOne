const fs=require('node:fs/promises');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main(){
    const dir=path.resolve(process.argv[2]);
    process.env.TEMP=path.join(dir,'browser-tmp');process.env.TMP=process.env.TEMP;
    await fs.mkdir(process.env.TEMP,{recursive:true});
    const ref=JSON.parse(await fs.readFile(path.join(dir,'head-verification.json'),'utf8'));
    const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    try{
        const page=await browser.newPage(),errors=[];
        page.on('pageerror',e=>errors.push(String(e)));
        await page.goto(pathToFileURL(path.join(dir,'source-heads-3d.html')).href);
        for(const [i,id] of [ref.first,ref.second].entries()){
            await page.waitForSelector('#case option',{state:'attached'});await page.locator('#search').fill(id);
            for(let k=0;k<3;k++){
                await page.locator('#region').selectOption({index:k});
                await page.waitForFunction(([id,k])=>{const p=document.querySelector('#plot');return p.dataset.case===id && p.dataset.region===String(k)},[id,k]);
                const got=await page.evaluate(([b,h])=>{const p=document.querySelector('#plot'),t=p.data[0],j=b*40+h;
                    p.emit('plotly_click',{points:[{x:b,y:h}]});
                    return {mass:t.customdata[j],delta:t.z[j],size:t.z.length,limits:[t.marker.cmin,t.marker.cmax]}},ref.position);
                assert.equal(got.size,1600);assert.deepEqual(got.limits,[-1,1]);assert.deepEqual(got.mass,ref.probe[i][k]);
                assert.equal(got.delta,got.mass[0]-got.mass[1]);assert.ok((await page.locator('#raw').innerText()).includes('B'+ref.position[0]+'/H'+ref.position[1]));
            }
        }
        await page.locator('#search').fill('absent-trial-99999');assert.equal(await page.locator('#plot').innerText(),'无');assert.deepEqual(errors,[]);
        await fs.writeFile(path.join(dir,'source-browser.json'),JSON.stringify({realPrompts:2,sourceRegions:3,headsPerScene:1600,lock:[-1,1],checked:ref.position,errors}));
    }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
