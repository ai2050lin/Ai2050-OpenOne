const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const [origin, out] = process.argv.slice(2);
  const api = origin+'/api/research/workspace/private/archives/phase3135-branch-sources';
  const ctx = await chromium.launchPersistentContext(path.join(out, 'tmp','browser-profile'), {
    executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe', headless:true,
    viewport:{width:1460,height:1000}, args:['--disable-background-networking','--disable-crash-reporter']
  });
  try {
    const page=await ctx.newPage(), errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    await page.route('**/*',r=>new URL(r.request().url()).origin===origin?r.continue():r.abort());
    await page.goto(origin);
    const view=page.getByRole('group',{name:'B39 来源回放'});
    const doc=await (await page.request.get(api)).json();
    const live=await (await page.request.get(api+'/blocks/39?'+new URLSearchParams({case:doc.caseId,row:'clean'}))).json();
    const expectedGate=Buffer.from(live.fields.mlp_gate,'base64').readFloatLE();
    await view.getByLabel('MLP 数值').selectOption('mlp_gate');
    await page.waitForFunction(v=>document.querySelector('[aria-label="3D 神经元读数"]')?.textContent===String(v),expectedGate);
    const awaitCase=v=>page.waitForFunction(x=>document.querySelector('[aria-label="实测原题"]')?.value===x,v);
    const missing={};
    for (const frame of ['caption','review']) {
      const held=doc.study.cases.find(v=>v.includes('-'+frame+'-蓝绿-0'));
      const heldDoc=await (await page.request.get(api+'?'+new URLSearchParams({case:held}))).json();
      await view.getByLabel('实测原题').selectOption(held);await awaitCase(held);
      if (heldDoc.study.missing) {
        await view.getByText(/分支干预无/).waitFor();
        assert.equal(await view.getByLabel('观测').locator('option[value="edit_x"]').count(),0);
        const bad=await page.request.get(api+'/blocks/39?'+new URLSearchParams({case:held,row:'edit_x'}));
        assert.equal(bad.status(),404);
        await view.getByLabel('观测').selectOption('x');
        const d=heldDoc.study.peaks.x;
        const field=await (await page.request.get(api+'/blocks/39?'+new URLSearchParams({case:held,row:'x'}))).json();
        const value=Buffer.from(field.fields.branch_residual,'base64').readFloatLE(4*d);
        await view.getByRole('button',{name:'定位最大绝对值坐标 D'+d}).click();
        await page.waitForFunction(v=>document.querySelector('[aria-label="对象详情"] output')?.textContent===String(v),value);
        missing[frame]={case:held,actual:heldDoc.study.actual,wordingGate:heldDoc.study.wordingGate,
          why:heldDoc.study.missing,position:field.position,token:field.tokenId,index:d,value,missingStatus:bad.status()};
      }
    }
    const id=doc.study.cases.find(v=>v.includes('-practice-蓝绿-1'));
    await view.getByLabel('实测原题').selectOption(id);
    const next=await (await page.request.get(api+'?'+new URLSearchParams({case:id}))).json();
    await awaitCase(id);
    const readouts={};
    for(const row of ['a','edit_x','edit_control_x']) {
      await view.getByLabel('观测').selectOption(row);
      const d=next.study.peaks[row];
      const block=await (await page.request.get(api+'/blocks/39?'+new URLSearchParams({case:id,row}))).json();
      const val=Buffer.from(block.fields.branch_residual,'base64').readFloatLE(4*d);
      await view.getByRole('button',{name:'定位最大绝对值坐标 D'+d}).click();
      await page.waitForFunction(v=>document.querySelector('[aria-label="对象详情"] output')?.textContent===String(v),val);
      readouts[row]={coordinate:d,value:val,position:block.position,token:block.tokenId};
    }
    await view.getByText('颜色词读出',{exact:true}).click();
    await view.getByLabel('颜色词').selectOption('蓝');
    await view.getByText('干预后的首 token ID '+next.study.effects.x.control_output.top,{exact:false}).waitFor();
    await view.getByText('两条来源的贡献',{exact:true}).click();
    await view.getByLabel('比较量').selectOption('蓝_raw');
    await view.getByText(/扣除等幅对照后/).waitFor();
    const canvas=page.locator('.ow-viewport canvas');
    await canvas.scrollIntoViewIfNeeded();
    const size=await canvas.boundingBox();
    assert.ok(size&&size.width>200&&size.height>100);
    await page.screenshot({path:path.join(out,'branch-source-3d.png')});
    const counter=next.study.cell.counters?.find(other=>other!==id);
    if(counter) {
      await view.getByRole('button',{name:'查看反例或未过门题'}).click();
      await awaitCase(counter);
    }
    await view.getByLabel('实测原题').selectOption(id);
    await awaitCase(id);
    await view.getByRole('button',{name:'打开配对原题'}).click();
    await awaitCase(next.study.donor);
    await page.getByRole('tab',{name:'成果与方法',exact:true}).click();
    await page.getByRole('tab',{name:'测试记录',exact:true}).click();
    await page.getByLabel('记录来源').selectOption('center');
    await page.getByRole('button',{name:/纸偶帽檐颜色在 B39/}).click();
    await page.getByText('逐题结果与下载',{exact:true}).click();
    await page.getByRole('button',{name:'读取逐题结果',exact:true}).click();
    await page.locator('.tr-detail summary').filter({hasText:doc.caseId}).click();
    await page.getByRole('button',{name:'在 3D 中回放本题',exact:true}).click();
    await awaitCase(doc.caseId);
    await view.getByLabel('MLP 数值').waitFor();
    await page.locator('.ow-viewport canvas').scrollIntoViewIfNeeded();
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(out,'browser-check.json'),JSON.stringify({case:doc.caseId,heldout:missing,editedPilot:id,
      paired:next.study.donor,counter,expectedGate,readouts,receipt:doc.receiptSha256,fromRecords:true,errors},null,2));
  } finally {await ctx.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
