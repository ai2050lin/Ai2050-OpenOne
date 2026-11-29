const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const [origin,out]=process.argv.slice(2);
  const api=origin+'/api/research/workspace/private/archives/phase3135-color-response-format';
  const ctx=await chromium.launchPersistentContext(path.join(out,'tmp','browser-profile'),{
    executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,
    viewport:{width:1460,height:1000},args:['--disable-background-networking','--disable-crash-reporter']});
  try {
    const page=await ctx.newPage(),errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    await page.route('**/*',r=>new URL(r.request().url()).origin===origin?r.continue():r.abort());
    await page.goto(origin);
    const view=page.getByRole('group',{name:'B39 来源回放'});
    const doc=await (await page.request.get(api)).json(),inspected=[];
    for(const id of [doc.caseId,'puppet-brim-975209-caption-蓝绿-0','puppet-brim-975208-review-蓝绿-0']) {
      await view.getByLabel('实测原题').selectOption(id);
      const item=await (await page.request.get(api+'?'+new URLSearchParams({case:id}))).json();
      const p=item.study.formatAudit;
      await view.getByLabel('归档生成步').filter({hasText:p.free_token_ids.join('、')}).waitFor();
      await view.getByText(/分支干预无/).waitFor();
      inspected.push({id,category:p.category,step:p.step,firstColor:p.first_color,ended:p.ended});
    }
    await page.getByRole('tab',{name:'成果与方法',exact:true}).click();
    await page.getByRole('tab',{name:'测试记录',exact:true}).click();
    await page.getByLabel('记录来源').selectOption('center');
    await page.getByRole('button',{name:/同一纸偶原题的六 token 内颜色与作答格式/}).click();
    await page.getByText('逐题结果与下载',{exact:true}).click();
    await page.getByRole('button',{name:'读取逐题结果',exact:true}).click();
    const first='puppet-brim-975200-practice-蓝绿-0';
    await page.locator('.tr-detail summary').filter({hasText:first}).click();
    await page.getByRole('button',{name:'在 3D 中回放本题',exact:true}).click();
    await page.waitForFunction(x=>document.querySelector('[aria-label="实测原题"]')?.value===x,first);
    await view.getByLabel('归档生成步').waitFor();
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(out,'browser-check.json'),JSON.stringify({inspected,fromRecords:true,
      receipt:doc.study.formatAudit.receipt,errors},null,2));
  } finally {await ctx.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
