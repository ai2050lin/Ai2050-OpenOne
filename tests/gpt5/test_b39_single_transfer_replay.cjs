const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const [origin,out,identity='phase3129-b39-single-transfer']=process.argv.slice(2);
  const api=origin+'/api/research/workspace/private/archives/'+identity;
  const ctx=await chromium.launchPersistentContext(path.join(out,'tmp','replay-profile'),{
    executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,
    viewport:{width:1500,height:1000},args:['--disable-background-networking','--disable-crash-reporter']});
  try {
    const page=await ctx.newPage(), errors=[];
    page.on('pageerror',err=>errors.push(err.message));
    await page.route('**/*',r=>new URL(r.request().url()).origin===origin?r.continue():r.abort());
    await page.goto(origin);
    const view=page.getByRole('group',{name:'独立家族单元干预回放'});
    await view.waitFor();
    const doc=await (await page.request.get(api)).json();
    const check=async(id,row)=>{
      const packet=await (await page.request.get(api+'/blocks/39?case='+encodeURIComponent(id)+'&row='+row)).json();
      for(const measure of ['mlp_gate','mlp_value','mlp_activation']){
        const value=Buffer.from(packet.fields[measure],'base64').readFloatLE(4*packet.mlpIndices.indexOf(16269));
        await view.getByLabel('MLP 数值').selectOption(measure);
        await page.waitForFunction(v=>document.querySelector('[aria-label="3D 神经元读数"]')?.textContent.includes(String(v)),value);
      }
      return [packet.position,packet.tokenId];
    };
    const first=await check(doc.caseId,'clean');
    const lexical=doc.study.colorReadout;
    const readToken=async(state,basis)=>{
      await view.getByLabel('词表尺度').selectOption(basis);
      const id=lexical.choices['蓝'][0], expected=state.tokens[id];
      const row=view.getByRole('table',{name:'颜色词原值'}).getByRole('row').nth(1);
      await row.getByText(String(id),{exact:true}).waitFor();
      assert.equal(await row.getByRole('cell').nth(2).innerText(),String(expected[basis]));
      assert.equal(await row.getByRole('cell').nth(3).innerText(),String(expected.rank));
    };
    if(lexical){
      await view.getByText('蓝黄词表读出',{exact:true}).click();
      await readToken(lexical.baseline,'raw');
    }
    await view.getByLabel('观测',{exact:true}).selectOption('donor');
    assert.deepEqual(await check(doc.caseId,'donor'),first);
    if(lexical)await readToken(lexical.donorBaseline,'logp');
    let worst=null;
    if(doc.study.missing){
      await view.getByText(/干预 · 无/).waitFor();
    }else{
      await view.getByLabel('观测',{exact:true}).selectOption('edit');
      if(lexical)await readToken(lexical.arms['single_'+doc.study.largeArm].edit,'centered');
      await view.getByLabel('干预单元').selectOption('rest');
      await view.getByLabel('换入',{exact:true}).selectOption('GU');
      await view.getByLabel('观测',{exact:true}).selectOption('control');
      await page.waitForFunction(()=>new URLSearchParams(location.search).get('observeArchiveRow')==='control_rest_GU');
      if(lexical)await readToken(lexical.arms.rest_GU.control,'raw');
      await view.getByText('本题检验',{exact:true}).click();
      worst=lexical?lexical.worst:doc.study.worst;
      if(worst!==doc.caseId){
        await view.getByRole('button',{name:lexical?'查看尺度差异最大题':'查看本格预测误差最大题'}).click();
        await page.waitForFunction(id=>document.querySelector('[aria-label="实测原题"]')?.value===id,worst);
      }
    }
    await page.getByRole('tab',{name:'成果与方法',exact:true}).click();
    await page.getByRole('tab',{name:'测试记录',exact:true}).click();
    await page.getByLabel('记录来源').selectOption('center');
    await page.getByRole('button',{name:lexical?/干预后蓝词与黄词各自的词表读出/:/独立名牌交接家族中 B39/}).click();
    await page.getByText('逐题结果与下载',{exact:true}).click();
    await page.getByRole('button',{name:'读取逐题结果',exact:true}).click();
    await page.locator('.tr-detail summary').filter({hasText:doc.caseId}).click();
    await page.getByRole('button',{name:'在 3D 中回放本题',exact:true}).click();
    await page.waitForFunction(a=>document.querySelector('[aria-label="实测原题"]')?.value===a.id&&
      new URLSearchParams(location.search).get('observeArchive')===a.identity,{id:doc.caseId,identity});
    await page.locator('.ow-viewport canvas').scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(out,'b39-single-transfer.png')});
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(out,'browser-check.json'),JSON.stringify({case:doc.caseId,first,worst,
      fromRecords:true,receipt:doc.receiptSha256,analysis:lexical?.receipt,missing:doc.study.missing,errors},null,2));
  } finally {await ctx.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
