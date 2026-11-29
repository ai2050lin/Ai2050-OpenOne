const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main(){
  const folder=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(folder,'view-check.json'),'utf8'));
  const answers=new Map((await fs.readFile(path.join(folder,'native-answers.jsonl'),'utf8')).trim().split(/\r?\n/).map(s=>{const a=JSON.parse(s);return [a.case_id,a.output];}));
  process.env.TEMP=process.env.TMP=path.join(folder,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
  const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
  try{
    const p=await b.newPage(),errors=[];p.on('pageerror',e=>errors.push(String(e)));
    const url=pathToFileURL(path.join(folder,v.page)).href,fig=p.locator('#fig');
    const ready=k=>p.waitForFunction(key=>document.querySelector('#fig').dataset.ready===key,k);
    await p.goto(url+'#'+encodeURIComponent(v.checks[0].id));await ready(v.checks[0].id+'/3/embed');
    assert.equal(await p.locator('#item option').count(),v.n);
    for(const [i,c] of v.checks.entries()){
      await p.evaluate(([index,pos,field])=>{
        const item=document.getElementById('item');item.value=String(index);document.getElementById('pos').selectedIndex=pos;
        document.getElementById('field').value=field;item.dispatchEvent(new Event('change'));
      },[i,c.position,c.field]);
      await ready([c.id,c.position,c.field].join('/'));
      assert.ok((await p.locator('#details').textContent()).includes(JSON.stringify(answers.get(c.id))));
      assert.deepEqual(await fig.evaluate(f=>[f.data[0].z.length,f.data[0].marker.cmin,f.data[0].marker.cmax]),[5120,-v.scale,v.scale]);
      await fig.evaluate((f,i)=>f.emit('plotly_click',{points:[{pointNumber:i}]}),c.coordinate);
      assert.deepEqual(JSON.parse(await p.locator('#raw').textContent()),c);
    }
    await p.evaluate(()=>{document.getElementById('pos').selectedIndex=1;const item=document.getElementById('item');item.value=String(item.length-1);item.dispatchEvent(new Event('change'));});
    await ready('missing');assert.ok((await p.locator('#details').textContent()).includes('名称留空'));
    await p.fill('#find','Shiraz');assert.equal(await p.locator('#item option').count(),4);
    await p.waitForFunction(()=>document.querySelector('#fig').dataset.ready?.startsWith('shiraz/'));
    await p.fill('#find','unmatched-193');await ready('empty');assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({cases:v.n,checked:v.checks.length,missing:true,empty:true,errors}));
  } finally {await b.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
