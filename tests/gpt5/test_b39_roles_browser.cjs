const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const [origin,out] = process.argv.slice(2);
  const ctx = await chromium.launchPersistentContext(path.join(out,'tmp','profile'),{
    executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,
    viewport:{width:1440,height:1000},args:['--disable-background-networking','--disable-crash-reporter']});
  try {
    const page=await ctx.newPage(),errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    await page.route('**/*',r=>new URL(r.request().url()).origin===origin?r.continue():r.abort());
    const api=origin+'/api/research/workspace/private/archives/phase3131-cross-color-roles';
    await page.goto(origin);
    const initial=await (await page.request.get(api)).json();
    const view=page.getByRole('group',{name:'跨颜色原题回放'});
    const panel=view.getByRole('region',{name:'目标色与竞争色'});
    async function check(packet){
      await view.getByText('Token '+packet.rows[0].position+'（ID '+packet.rows[0].tokenId+'）').waitFor();
      const v=packet.study.roleComparison.values;
      await panel.getByText('原始 G '+v.G+' · 有效门 SiLU(G) '+v.H+' · U '+v.U+' · A '+v.A,{exact:true}).waitFor();
      for(const [m,k] of [['mlp_value','U'],['mlp_gate','G'],['mlp_activation','A']]){
        await view.getByLabel('MLP 数值').selectOption(m);
        const current=await (await page.request.get(api+'/blocks/39?row=clean&case='+encodeURIComponent(packet.caseId))).json();
        const actual=Buffer.from(current.fields[m],'base64').readFloatLE(4*current.mlpIndices.indexOf(16269));
        assert.equal(actual,v[k]);
      }
    }
    await check(initial);
    await panel.getByText('同家族配对原题',{exact:true}).click();
    const opposite=initial.study.roleComparison.pairs.find(p=>!p.ok);
    assert.ok(opposite);
    await panel.getByRole('button',{name:'查看配对 '+opposite.key,exact:true}).click();
    const paired=await (await page.request.get(api+'?case='+encodeURIComponent(opposite.other))).json();
    await check(paired);
    await page.getByRole('tab',{name:'成果与方法',exact:true}).click();
    await page.getByRole('tab',{name:'测试记录',exact:true}).click();
    await page.getByLabel('记录来源').selectOption('center');
    await page.getByRole('button',{name:/四色同题门值/}).click();
    await page.getByText('逐题结果与下载',{exact:true}).click();
    await page.getByRole('button',{name:'读取逐题结果',exact:true}).click();
    await page.locator('.tr-detail summary').filter({hasText:initial.caseId}).click();
    await page.getByRole('button',{name:'在 3D 中回放本题',exact:true}).click();
    await check(initial);
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(out,'browser-check.json'),JSON.stringify({case:initial.caseId,
      counterexample:opposite,matchedCase:paired.caseId,fromRecords:true,receipt:initial.study.roleComparison.receipt,errors},null,2));
  } finally {await ctx.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
