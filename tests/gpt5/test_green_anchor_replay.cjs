const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const [origin,out,id='phase3132-green-anchor'] = process.argv.slice(2);
  const api=origin+'/api/research/workspace/private/archives/'+id;
  const ctx=await chromium.launchPersistentContext(path.join(out,'tmp','browser-profile'),{
    executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,
    viewport:{width:1450,height:1020},args:['--disable-background-networking','--disable-crash-reporter']});
  try {
    const page=await ctx.newPage(),errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    await page.route('**/*',r=>new URL(r.request().url()).origin===origin?r.continue():r.abort());
    await page.goto(origin);
    const view=page.getByRole('group',{name:'固定绿色的单元回放'});
    const get=async caseId=>(await page.request.get(api+(caseId?'?case='+encodeURIComponent(caseId):''))).json();
    const first=await get();
    async function natural(doc){
      await view.getByLabel('实测原题').waitFor();
      await page.waitForFunction(v=>document.querySelector('[aria-label="实测原题"]')?.value===v,doc.caseId);
      for(const [k,m] of [['G','mlp_gate'],['U','mlp_value'],['A','mlp_activation']]){
        await view.getByLabel('MLP 数值').selectOption(m);
        await page.waitForFunction(v=>document.querySelector('[aria-label="3D 神经元读数"]')?.textContent.includes(String(v)),doc.study.unitValues[k]);
      }
    }
    await natural(first);
    await view.getByText('门值预测',{exact:true}).click();
    const predicted=view.getByRole('table',{name:'冻结预测与原值'});
    assert.equal(await predicted.locator('tbody tr').first().locator('td').nth(3).innerText(),String(first.study.predictions.H.additive));
    const noBlue=first.study.cases.find(c=>c.includes('黄绿')&&c.includes('form'));
    await view.getByLabel('实测原题').selectOption(noBlue);
    const second=await get(noBlue);
    await natural(second);
    await view.getByLabel('观测',{exact:true}).selectOption('donor');
    await view.getByRole('button',{name:'打开供体原题'}).click();
    const donor=await get(second.study.pairId);
    await natural(donor);
    let checkedControl=false;
    if(!donor.study.missing){
      await view.getByLabel('观测',{exact:true}).selectOption('control_G');
      const values=view.getByRole('table',{name:'四色原值'});
      if(!await values.isVisible())await view.getByText('四色词表读出',{exact:true}).click();
      for(const basis of ['raw','logp']){
        await view.getByLabel('四色尺度').selectOption(basis);
        const cells=values.locator('tbody tr').nth(1).locator('td');
        assert.equal(await cells.nth(1).innerText(),String(donor.study.effects.G.control.groups['蓝'][basis]));
        assert.equal(await cells.nth(2).innerText(),String(donor.study.effects.G.native.groups['蓝'][basis]-donor.study.effects.G.control.groups['蓝'][basis]));
      }
      await view.getByText(/原生恢复已核对/).waitFor(); checkedControl=true;
    }else await view.getByText(/干预 · 无/).waitFor();
    let doseAudit;
    if(first.study.doseAudit){
      const focus=await get(first.study.doseAudit.focusCase);
      await view.getByLabel('实测原题').selectOption(focus.caseId);
      await view.getByLabel('观测',{exact:true}).selectOption('control_U');
      await view.getByText('剂量为什么失配',{exact:true}).click();
      const u=focus.study.doseAudit.arms.U, worst=u.energy.worst;
      await view.getByText('失配概率预测 · 无（训练问法的失配家族不足）',{exact:true}).waitFor();
      assert.equal(await view.getByRole('table',{name:'舍入前后平方和变化'}).locator('tbody tr').nth(1).locator('td').nth(2).innerText(),String(u.energy.bands.half.net));
      await view.getByRole('button',{name:'在 3D 定位最大误差坐标'}).click();
      await page.waitForFunction(expected=>document.querySelector('[aria-label="对象详情"] output')?.textContent===String(expected),worst.actual);
      await view.getByRole('button',{name:'查看半步解释的反例'}).click();
      await page.waitForFunction(v=>document.querySelector('[aria-label="实测原题"]')?.value===v,focus.study.doseAudit.counterCase);
      doseAudit={case:focus.caseId,counter:focus.study.doseAudit.counterCase,index:worst.index,actual:worst.actual,receipt:focus.study.doseAudit.receipt};
    }
    await page.getByRole('tab',{name:'成果与方法',exact:true}).click();
    await page.getByRole('tab',{name:'测试记录',exact:true}).click();
    await page.getByLabel('记录来源').selectOption('center');
    await page.getByRole('button',{name:first.study.doseAudit?/等幅控制的 BF16 残差落点/:/固定绿色的新货箱家族/}).click();
    await page.getByText('逐题结果与下载',{exact:true}).click();
    await page.getByRole('button',{name:'读取逐题结果',exact:true}).click();
    await page.locator('.tr-detail summary').filter({hasText:first.caseId}).click();
    await page.getByRole('button',{name:'在 3D 中回放本题',exact:true}).click();
    await natural(first);
    await page.locator('.ow-viewport canvas').scrollIntoViewIfNeeded();
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(out,'browser-check.json'),JSON.stringify({case:first.caseId,
      noBlue,donor:donor.caseId,position:first.rows[0].position,token:first.rows[0].tokenId,
      fromRecords:true,checkedControl,doseAudit,receipt:first.receiptSha256,errors},null,2));
  } finally {await ctx.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
