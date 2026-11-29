const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const [origin,out,entry='phase3118-b39-boundary']=process.argv.slice(2);
  const api=origin+'/api/research/workspace/private/archives/'+encodeURIComponent(entry);
  const browser=await chromium.launchPersistentContext(path.join(out,'browser-profile'),{
    executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,
    viewport:{width:1500,height:1000},args:['--disable-background-networking','--disable-crash-reporter'],
  });
  try {
    const page=await browser.newPage();
    const errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    await page.route('**/*',route=>new URL(route.request().url()).origin===origin?route.continue():route.abort());
    await page.goto(origin);
    const viewer=page.getByRole('group',{name:'B39 临界选词回放'});
    const get=async url=>{
      const r=await page.request.get(url);
      assert.ok(r.ok(),url);
      return r.json();
    };
    const index=await get(api);
    await viewer.getByText('原生首词 蓝 · 改读首词 红').waitFor();
    await page.locator('.ow-viewport canvas').waitFor();
    await viewer.getByText('单元阻断与原生恢复',{exact:true}).click();
    await viewer.locator('summary').filter({hasText:'已见原题 · 分差'}).click();
    const four=viewer.getByRole('row').filter({hasText:'前 4 单元'});
    assert.equal(await four.getByRole('cell').last().textContent(),'蓝 / 红');
    await four.scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(out,'b39-diagnostic.png')});
    await viewer.getByLabel('B39 条件').selectOption('boundary_gradient');
    const gradient=await get(api+'/blocks/39?row=boundary_gradient&case='+encodeURIComponent(index.caseId));
    const scoreBytes=Buffer.from(gradient.fields.mlp_attribution,'base64');
    assert.equal(scoreBytes.length/4,17408);
    const gradValue=scoreBytes.readFloatLE(index.study.receiver.index*4);
    await page.waitForFunction(v=>document.querySelector('[aria-label="3D 神经元读数"]')?.textContent===String(v),gradValue);
    const fresh=index.study.cases.find(id=>id==='b39direct-inspection-022-0')||
      index.study.cases.find(id=>id.startsWith('b39-ledger'));
    await viewer.getByLabel('实测原题').selectOption(fresh);
    await page.waitForFunction(v=>document.querySelector('[aria-label="实测原题"]')?.value===v,fresh);
    const manifest=await get(api+'?case='+encodeURIComponent(fresh));
    const key=manifest.rows.find(r=>r.key==='natural_base')?.key||
      manifest.rows.find(r=>r.key==='paired_base')?.key||'route_delta';
    if(key==='natural_base'){
      assert.equal(manifest.study.colorTokens[manifest.study.conditions.natural.arms.top16.token],'红');
      assert.equal(manifest.study.colorTokens[manifest.study.conditions.natural.arms.top16.control_token],'蓝');
    }
    await viewer.getByLabel('B39 条件').selectOption(key);
    const field=await get(api+'/blocks/39?row='+key+'&case='+encodeURIComponent(fresh));
    const i=field.mlpIndices.indexOf(manifest.study.receiver.index);
    const values={};
    for(const name of ['mlp_activation','mlp_gate','mlp_value']){
      values[name]=Buffer.from(field.fields[name],'base64').readFloatLE(i*4);
      await viewer.getByLabel('实测 MLP 数值').selectOption(name);
      await page.waitForFunction(v=>document.querySelector('[aria-label="3D 神经元读数"]')?.textContent===String(v),values[name]);
    }
    await page.locator('.ow-viewport canvas').scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(out,'b39-unit-3d.png')});
    const permalink=new URL(page.url());
    permalink.searchParams.set('observeStudyCase',fresh);
    await page.goto(permalink.toString());
    await page.waitForFunction(id=>document.querySelector('[aria-label="实测原题"]')?.value===id,fresh);
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(out,'browser-check.json'),JSON.stringify({cases:index.study.cases.length,
      caseId:fresh,condition:key,unit:manifest.study.receiver.index,position:field.position,token:field.tokenId,
      permalink:permalink.toString(),gradValue,gradientUnits:scoreBytes.length/4,values,errors},null,2));
  } finally {
    await browser.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
