const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const [origin, output, runDir, entry='phase3120-b39-dose'] = process.argv.slice(2);
  const rows = (await fs.readFile(path.join(runDir,'case_results.jsonl'),'utf8')).trim()
    .split(/\r?\n/).map(line => JSON.parse(line));
  const fresh = rows.filter(r => r.panel !== 'diagnostic');
  const row = fresh.find(r => r.conditions.natural) || fresh.find(r => r.conditions.paired) ||
    fresh.find(r => !r.free_correct) || fresh[0];
  const condition = ['natural','paired','routed'].find(key => row.conditions[key]);
  const empty = !Object.keys(row.conditions).length ? row : fresh.find(r => !Object.keys(r.conditions).length);
  const api = origin+'/api/research/workspace/private/archives/'+encodeURIComponent(entry);
  const browser = await chromium.launchPersistentContext(path.join(output,'browser-profile'),{
    executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,
    viewport:{width:1500,height:1000},args:['--disable-background-networking','--disable-crash-reporter'],
  });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror',e=>errors.push(e.message));
    await page.route('**/*',r=>new URL(r.request().url()).origin===origin?r.continue():r.abort());
    const get = async url => {
      const res = await page.request.get(url);
      assert.ok(res.ok(),url);
      return res.json();
    };
    await page.goto(origin);
    const viewer = page.getByRole('group',{name:'B39 临界选词回放'});
    await viewer.waitFor();
    const index = await get(api);
    assert.equal(index.study.cases.length, rows.length);
    await viewer.getByLabel('B39 条件').selectOption('boundary_gradient');
    const field = await get(api+'/blocks/39?row=boundary_gradient&case='+encodeURIComponent(index.caseId));
    assert.equal(Buffer.from(field.fields.mlp_attribution,'base64').length,17408*4);
    await viewer.getByLabel('实测原题').selectOption(row.case_id);
    const item = await get(api+'?case='+encodeURIComponent(row.case_id));
    assert.equal(item.text,row.input);
    assert.deepEqual(item.study.conditions,row.conditions);
    const key = condition ? condition+'_base' : 'clean';
    await viewer.getByLabel('B39 条件').selectOption(key);
    const block = await get(api+'/blocks/39?row='+key+'&case='+encodeURIComponent(row.case_id));
    const measured = block.mlpIndices.indexOf(item.study.receiver.index);
    assert.ok(measured>=0);
    const values = {};
    for(const name of ['mlp_activation','mlp_gate','mlp_value']) {
      values[name]=Buffer.from(block.fields[name],'base64').readFloatLE(4*measured);
      await viewer.getByLabel('实测 MLP 数值').selectOption(name);
      await page.waitForFunction(v=>document.querySelector('[aria-label="3D 神经元读数"]')?.textContent===String(v),values[name]);
    }
    await viewer.getByText('单元阻断与原生恢复',{exact:true}).click();
    if(condition) {
      const state=row.conditions[condition];
      const label={natural:'天然临界',paired:'配对输入插值临界',routed:'选源改读临界'}[condition];
      await viewer.locator('summary').filter({hasText:label+' · 分差'}).click();
      const group=viewer.getByRole('row').filter({hasText:'同剂量 · 前 16 单元'});
      await group.getByText(state.arms.equal16.dose.map(v=>v.toFixed(3)).join(' / '),{exact:true}).waitFor();
      await viewer.getByText('同题目标写入剂量 '+state.common_dose.toFixed(3),{exact:true}).waitFor();
    }
    await page.locator('.ow-viewport canvas').scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(output,'b39-dose-3d.png')});
    const link=new URL(page.url());
    link.searchParams.set('observeStudyCase',row.case_id);
    if(empty) {
      if (empty.case_id !== row.case_id) {
        await viewer.getByLabel('实测原题').selectOption(empty.case_id);
        await viewer.getByLabel('B39 条件').selectOption('clean');
        const disclosure = viewer.locator('details.v8-overview-fold').first();
        if (!(await disclosure.evaluate(e=>e.open))) await disclosure.locator('summary').first().click();
      }
      await viewer.getByText(/干预原值 · 无/).waitFor();
    }
    await page.goto(link.toString());
    await page.waitForFunction(id=>document.querySelector('[aria-label="实测原题"]')?.value===id,row.case_id);
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(output,'browser-check.json'),JSON.stringify({
      cases:rows.length,case:row.case_id,condition:key,unit:item.study.receiver.index,
      position:block.position,token:block.tokenId,values,gradientUnits:17408,
      commonDose:condition?row.conditions[condition].common_dose:null,emptyCase:empty?.case_id,
      permalink:link.toString(),errors,
    },null,2));
  } finally { await browser.close(); }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
