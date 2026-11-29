const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function main(){
 const folder=path.resolve(process.argv[2]),v=JSON.parse(await fs.readFile(path.join(folder,'view-check.json'),'utf8'));
 process.env.TEMP=process.env.TMP=path.join(folder,'browser-tmp');await fs.mkdir(process.env.TEMP,{recursive:true});
 const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',
   args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-background-networking']});
 try{
  const p=await browser.newPage(),errors=[];p.on('pageerror',e=>errors.push(String(e)));
  for(const c of v.checks){
   await p.goto(pathToFileURL(path.join(folder,v.page)).href+'#'+encodeURIComponent(c.noun));
   assert.equal(await p.locator('#item option').count(),v.n);
   await p.selectOption('#frame',String(c.frame));
   assert.equal(await p.locator('#question').textContent(),c.prompt);
   assert.ok((await p.locator('#raw').textContent()).includes('实际回答　'+c.output+'　'));
   const inner=p.frameLocator('#field');
   for(const [k,val] of Object.entries(c.values)){
    await inner.locator('#field').selectOption(k);
    const fig=inner.locator('#fig[data-ready="'+c.case_id+'/'+k+'"]');await fig.waitFor();
    assert.equal(await fig.evaluate(e=>e.data[0].z.length),5120);
    await fig.evaluate((e,i)=>e.emit('plotly_click',{points:[{pointNumber:i}]}),c.coordinate);
    assert.deepEqual(JSON.parse(await inner.locator('#raw').textContent()),{case:c.case_id,token:c.token,field:k,coordinate:c.coordinate,value:val});
   }
  }
  await p.fill('#search','fork');let norm=await p.locator('#refs').textContent();assert.ok(norm.includes('silver')&&norm.includes('gray'));
  await p.fill('#search','neil');assert.equal(await p.locator('#field').isVisible(),false);assert.equal(await p.locator('#raw').textContent(),'无');
  await p.fill('#search','missing-identity-xyz');assert.equal(await p.locator('#item option').count(),0);
  assert.equal(await p.locator('#status').textContent(),'无');assert.deepEqual(errors,[]);
  await fs.writeFile(path.join(folder,'browser.json'),JSON.stringify({names:v.n,questions:v.checks.length,coordinates:v.checks.length*3,empty:true,disagreement:true,errors}));
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
