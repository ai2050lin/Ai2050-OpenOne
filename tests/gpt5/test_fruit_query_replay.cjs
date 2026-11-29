const fs=require('node:fs/promises'), path=require('node:path');
const assert=require('node:assert/strict'), {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main(){
    const dir=path.resolve(process.argv[2]),check=JSON.parse(await fs.readFile(path.join(dir,'component-validation.json'),'utf8'));
    process.env.TEMP=path.join(dir,'browser-tmp');process.env.TMP=process.env.TEMP;
    await fs.mkdir(process.env.TEMP,{recursive:true});
    const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
    try{
        const page=await browser.newPage(),errors=[];page.on('pageerror',e=>errors.push(String(e)));
        await page.goto(pathToFileURL(path.join(dir,'query-components-3d.html')).href+'#'+check.example,{timeout:90000});
        const ready=async key=>page.waitForFunction(key=>document.querySelector('#plot').dataset.ready===key,key);
        await ready(check.example+'|prob|0');
        const point=()=>page.evaluate(i=>{const p=document.querySelector('#plot'),a=p.data[0];p.emit('plotly_click',{points:[{pointNumber:i}]});return {z:a.z[i],c:a.marker.cmax,v:Number(document.getElementById('point').dataset.value),text:document.getElementById('point').textContent}},check.position);
        const first=await point();assert.equal(first.z,check.delta);assert.ok(first.text.includes('token '+check.token+' '));
        await page.locator('#channel').fill('127');await page.locator('#channel').press('Enter');
        await ready(check.example+'|prob|127');assert.equal((await point()).v,check.v127);
        await page.locator('#metric').selectOption('value');await ready(check.example+'|value|127');
        const second=await point();assert.equal(second.z,check.delta*check.v127);
        await page.locator('#channel').fill('5');await page.locator('#channel').press('Enter');await ready(check.example+'|value|5');assert.equal((await point()).c,second.c);
        await page.locator('#metric').selectOption('mlp');await ready(check.example+'|mlp|5');assert.equal(await page.evaluate(()=>document.getElementById('plot').data[0].x.length),8);
        assert.match(await page.locator('#point').innerText(),/B39 单元 6914/);
        await page.locator('#metric').selectOption('edits');await ready(check.example+'|edits|5');assert.match(await page.locator('#point').innerText(),/首词/);
        await page.locator('#search').fill('');await page.locator('#problem').selectOption(check.missing);await ready('empty');
        assert.ok((await page.locator('#raw').textContent()).length>25);
        await page.locator('#search').fill('no-such-accession-xxx');await ready('empty');assert.equal(await page.locator('#plot').textContent(),'无');
        assert.deepEqual(errors,[]);await fs.writeFile(path.join(dir,'browser-check.json'),JSON.stringify({example:check.example,token:check.token,position:check.position,channel:127,probabilityChange:first.z,weightedChange:second.z,locked:second.c,missing:check.missing,errors}));
    }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
