const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {chromium}=require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const [origin,out]=process.argv.slice(2);
  const api=origin+'/api/research/workspace/private/archives/phase3134-input-coordinates';
  const ctx=await chromium.launchPersistentContext(path.join(out,'tmp','browser-profile'),{
    executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,viewport:{width:1460,height:1000},
    args:['--disable-background-networking','--disable-crash-reporter']});
  try {
    const page=await ctx.newPage(),errors=[];
    page.on('pageerror',e=>errors.push(String(e)));
    await page.route('**/*',r=>new URL(r.request().url()).origin===origin?r.continue():r.abort());
    await page.goto(origin);
    const doc=await (await page.request.get(api)).json();
    const view=page.getByRole('group',{name:'B39 输入坐标回放'});
    const packet=doc.study.inputCoordinates,pair=packet.pair;
    await view.getByLabel('MLP 数值').selectOption('mlp_gate');
    await page.waitForFunction(n=>document.querySelector('[aria-label="3D 神经元读数"]')?.textContent===String(n),packet.raw[0]);
    await view.getByText('输入坐标预测',{exact:true}).click();
    await view.getByText(/本组预测未过门/).waitFor();
    const index=pair.selected[0],key=pair.channel==='G'?'gate_delta':'value_delta';
    const qs=new URLSearchParams({case:doc.caseId,row:key});
    const block=await (await page.request.get(api+'/blocks/39?'+qs)).json();
    const expected=Buffer.from(block.fields.input_read_coordinate,'base64').readFloatLE(4*index);
    await view.getByLabel('冻结候选坐标').selectOption(String(index));
    await page.waitForFunction(v=>document.querySelector('[aria-label="对象详情"] output')?.textContent===String(v),expected);
    await view.getByRole('button',{name:'打开配对原题'}).click();
    const awaitCase=id=>page.waitForFunction(v=>document.querySelector('[aria-label="实测原题"]')?.value===v,id);
    await awaitCase(pair.other);
    const worstButton=view.getByRole('button',{name:'查看本组最大预测误差题'});
    if(!await worstButton.isVisible())await view.getByText('输入坐标预测',{exact:true}).click();
    await worstButton.click();await awaitCase(pair.worst);
    await page.getByRole('tab',{name:'成果与方法',exact:true}).click();
    await page.getByRole('tab',{name:'测试记录',exact:true}).click();
    await page.getByLabel('记录来源').selectOption('center');
    await page.getByRole('button',{name:/B39 输入坐标对目标色门读入/}).click();
    await page.getByText('逐题结果与下载',{exact:true}).click();
    await page.getByRole('button',{name:'读取逐题结果',exact:true}).click();
    await page.locator('.tr-detail summary').filter({hasText:doc.caseId}).click();
    await page.getByRole('button',{name:'在 3D 中回放本题',exact:true}).click();
    await awaitCase(doc.caseId);
    await view.getByLabel('MLP 数值').waitFor();
    await page.locator('.ow-viewport canvas').scrollIntoViewIfNeeded();
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(out,'browser-check.json'),JSON.stringify({case:doc.caseId,paired:pair.other,worst:pair.worst,
      receipt:packet.receipt,fromRecords:true,index,value:expected,token:block.tokenId,position:block.position,errors},null,2));
  } finally {await ctx.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
