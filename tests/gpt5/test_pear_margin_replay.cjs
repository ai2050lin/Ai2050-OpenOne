const fs=require('node:fs/promises'), path=require('node:path'), assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main(){
  const folder=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(folder,'view-check.json'),'utf8'));
  process.env.TEMP=process.env.TMP=path.join(folder,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
  const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try{
    const p=await b.newPage(),errors=[];p.on('pageerror',e=>errors.push(String(e)));
    const url=pathToFileURL(path.join(folder,v.page)).href,fig=p.locator('#fig');
    const ready=k=>p.waitForFunction(key=>document.querySelector('#fig').dataset.ready===key,k);
    await p.goto(url+'#'+encodeURIComponent(v.checks[0].id));await ready(v.checks[0].id+'/3/margin');
    assert.equal(await p.locator('#item option').count(),v.n);
    for(const c of v.checks){
      await p.evaluate(id=>{location.hash=encodeURIComponent(id);},c.id);await ready(c.id+'/3/margin');
      assert.deepEqual(await fig.evaluate(f=>[f.data[0].marker.cmin,f.data[0].marker.cmax]),v.range);
      await fig.evaluate((f,i)=>f.emit('plotly_click',{points:[{pointNumber:i}]}),c.point);
      const val=JSON.parse(await p.locator('#raw').textContent());const {point,id,...rest}=c;
      assert.deepEqual(val,{case:id,...rest});
      assert.ok((await p.locator('#details').textContent()).includes(c.aggregate?'聚合分':'单个词元原始'));
    }
    await p.selectOption('#pos',{index:1});await ready('missing');
    assert.ok((await p.locator('#details').textContent()).includes('只在回答前'));
    await p.selectOption('#pos',{index:3});await ready(v.checks.at(-1).id+'/3/margin');
    await p.evaluate(()=>{location.hash='apremont%2Fcrop'});await ready('missing');
    assert.ok((await p.locator('#details').textContent()).includes('未纳入'));
    const c=v.native;
    await p.evaluate(([id,position,field])=>{
      document.getElementById('pos').selectedIndex=position;document.getElementById('field').value=field;
      location.hash=encodeURIComponent(id);},[c.id,c.position,c.field]);
    await ready([c.id,c.position,c.field].join('/'));
    await fig.evaluate((f,i)=>f.emit('plotly_click',{points:[{pointNumber:i}]}),c.coordinate);
    assert.deepEqual(JSON.parse(await p.locator('#raw').textContent()),c);
    await p.fill('#find','unmatched-489');await ready('empty');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({cases:v.n,verifiedScores:v.checks.length,aggregate:v.checks.filter(c=>c.aggregate).length,
         nativeToken:true,wrongPosition:true,unscored:true,empty:true,errors}));
  } finally {await b.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
