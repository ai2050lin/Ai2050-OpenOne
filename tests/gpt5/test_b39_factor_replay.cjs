const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const [origin, out] = process.argv.slice(2);
  const audit = JSON.parse(await fs.readFile(path.join(out,'verified-3d.json'),'utf8'));
  const ctx = await chromium.launchPersistentContext(path.join(out,'browser-profile'),{
    executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,
    args:['--disable-background-networking','--disable-crash-reporter'],viewport:{width:1450,height:950},
  });
  try {
    const page=await ctx.newPage();
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.route('**/*',r=>new URL(r.request().url()).origin===origin?r.continue():r.abort());
    await page.goto(origin);
    const viewer=page.getByRole('group',{name:'B39 临界选词回放'});
    await viewer.getByLabel('实测原题').selectOption(audit.case);
    await viewer.getByLabel('B39 条件').selectOption('paired_base');
    await page.locator('.ow-viewport canvas').waitFor();
    await viewer.getByText('单元阻断与原生恢复',{exact:true}).click();
    await viewer.getByText('G、U 加和预测',{exact:true}).click();
    const data=audit.factor.conditions.paired;
    const table=viewer.locator('table').filter({has:page.getByRole('columnheader',{name:'加和预测'})});
    const observed=await table.getByRole('row').last().getByRole('cell').allTextContents();
    assert.deepEqual(observed,['配对输入插值临界',...['gate','up','unchanged','add'].map(k=>String(data.prediction[k])),String(data.actual)]);
    await table.scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(out,'factor-prediction.png')});
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(out,'browser-check.json'),JSON.stringify({case:audit.case,
      token:audit.token,position:audit.position,observed,permalink:page.url(),errors},null,2));
  } finally { await ctx.close(); }
}
main().catch(e=>{console.error(e);process.exitCode=1});
