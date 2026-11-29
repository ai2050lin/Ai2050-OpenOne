const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
async function test(dir){
  const get=async n=>JSON.parse(await fs.readFile(path.join(dir,n),'utf8')), v=await get('view-check.json');
  process.env.TMP=process.env.TEMP=path.join(dir,'browser-tmp');await fs.mkdir(process.env.TMP,{recursive:true});
  const b=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--disable-background-networking']});
  try{
    const p=await b.newPage(),errors=[];p.on('pageerror',e=>errors.push(String(e)));
    await p.goto(pathToFileURL(path.join(dir,'物品原值-3D.html')).href+'#'+encodeURIComponent(v.picked));
    assert.equal(await p.locator('#item option').count(),v.count);
    assert.equal(await p.evaluate(()=>points.length),v.spectra);
    assert((await p.locator('#title').textContent()).includes(v.picked));
    assert.equal(Number(await p.locator('#value').textContent()),v.raw);
    await p.locator('#query').fill(v.alternate);assert.equal(await p.locator('#item option').count(),1);
    await p.locator('#query').fill('sp222');assert.equal(Number(await p.locator('#value').textContent()),v.raw);
    await p.locator('#wave').selectOption('600');assert.notEqual(Number(await p.locator('#value').textContent()),v.raw);
    await p.locator('#query').fill(v.blank);assert.equal(await p.locator('#value').textContent(),'无');assert(await p.locator('#wave').isDisabled());
    assert((await p.locator('#model').textContent()).includes('神经元原值：无'));
    await p.locator('#query').fill('invalid egg lookup');assert.equal(await p.locator('#item option').count(),0);
    const pt=await p.evaluate(()=>{let v=points.reduce((a,b)=>a.p[0]<b.p[0]?a:b);return {x:v.p[0],y:v.p[1],id:rows[v.i].case_id}});
    let box=await p.locator('#plot').boundingBox();await p.mouse.click(box.x+pt.x*box.width/980,box.y+pt.y*box.height/400);
    assert.equal(await p.evaluate(()=>rows[Number(combo.value)]?.case_id),pt.id);
    assert.deepEqual(errors,[]);await fs.writeFile(path.join(dir,'browser.json'),JSON.stringify({cases:v.count,visible_spectra:v.spectra,reference:v,point_clicked:pt.id,model_measured:false,errors}));
  }finally{await b.close()}
}
test(path.resolve(process.argv[2])).catch(e=>{console.error(e);process.exitCode=1});
