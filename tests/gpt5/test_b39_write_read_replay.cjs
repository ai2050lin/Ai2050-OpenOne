const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function check() {
  const [origin, output, identity='phase3125-b39-write-read'] = process.argv.slice(2);
  const api = origin + '/api/research/workspace/private/archives/'+identity;
  const browser = await chromium.launchPersistentContext(path.join(output, 'tmp', 'replay-profile'), {
    executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true, viewport: {width: 1520, height: 1000},
    args: ['--disable-background-networking', '--disable-crash-reporter'],
  });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.route('**/*', r => new URL(r.request().url()).origin === origin ? r.continue() : r.abort());
    await page.goto(origin);
    const viewer = page.getByRole('group', {name: '蓝黄写入与读出回放'});
    await viewer.waitFor();
    const index = await (await page.request.get(api)).json();
    const original = index.caseId;
    const partner = index.study.crossed.other.writer;
    const unit = index.study.unitCancellation ? index.study.receiver.index : 8578;
    const inspect = async id => {
      const field = await (await page.request.get(api+'/blocks/39?row=clean&case='+encodeURIComponent(id))).json();
      const values = {};
      for (const name of ['mlp_gate','mlp_value','mlp_activation']) {
        assert.ok(field.mlpIndices.includes(unit));
        values[name] = Buffer.from(field.fields[name],'base64').readFloatLE(4*field.mlpIndices.indexOf(unit));
        await viewer.getByLabel('MLP 数值',{exact:true}).selectOption(name);
        await page.waitForFunction(v => document.querySelector('[aria-label="3D 神经元读数"]')?.textContent.includes(String(v)), values[name]);
      }
      return {case:id,position:field.position,token:field.tokenId,values};
    };
    const first = await inspect(original);
    await viewer.getByText('写入、读出与预测',{exact:true}).click();
    await viewer.getByRole('button',{name:'查看同家族另一问法'}).click();
    await page.waitForFunction(v=>document.querySelector('[aria-label="实测原题"]')?.value===v,partner);
    const second = await inspect(partner);
    let calibration;
    if (index.study.calibration) {
      await viewer.getByText('等剂量校准',{exact:true}).click();
      await viewer.getByText(/本轮构造分差 · 无/).waitFor();
      await viewer.getByLabel('原值',{exact:true}).selectOption('matched_other');
      await page.waitForFunction(()=>document.querySelector('[aria-label="原值"]')?.value==='matched_other');
      const missingCase = 'by-optical-921700-lookup-0';
      await viewer.getByLabel('实测原题',{exact:true}).selectOption(missingCase);
      const missing = await (await page.request.get(api+'?case='+encodeURIComponent(missingCase))).json();
      assert.ok(missing.study.calibration.missing);
      if (!await viewer.getByText(/共同写入 · 无/).isVisible()) {
        await viewer.getByText('等剂量校准',{exact:true}).click();
      }
      await viewer.getByText(/共同写入 · 无/).waitFor();
      assert.equal(await viewer.getByLabel('原值',{exact:true}).locator('option[value="matched_own"]').count(),0);
      await viewer.getByLabel('实测原题',{exact:true}).selectOption(original);
      await viewer.getByLabel('原值',{exact:true}).selectOption('matched_own');
      calibration={original,missingCase,missing:missing.study.calibration.missing};
    }
    let cancellation;
    if (index.study.unitCancellation) {
      const target=await (await page.request.get(api+'?case='+encodeURIComponent(partner))).json();
      await viewer.getByText('四单元门值抵消',{exact:true}).click();
      await viewer.getByRole('button',{name:'U'+unit,exact:true}).click();
      await viewer.getByRole('button',{name:'查看联合写入相对误差最大题'}).click();
      const worst=target.study.unitCancellation.worst;
      await page.waitForFunction(v=>document.querySelector('[aria-label="实测原题"]')?.value===v,worst);
      await viewer.getByLabel('原值',{exact:true}).selectOption('project_I');
      const packet=await (await page.request.get(api+'/blocks/39?row=project_I&case='+encodeURIComponent(worst))).json();
      assert.equal(packet.derivation,'continuous_projection');
      assert.equal(Buffer.from(packet.fields.residual_intervention,'base64').length,4*5120);
      cancellation={unit,worst,token:packet.tokenId,position:packet.position,receipt:packet.analysisReceipt};
    }
    const finalRow=cancellation?'project_I':calibration?'matched_own':'GU';
    await viewer.getByLabel('原值',{exact:true}).selectOption(finalRow);
    await page.waitForFunction(key=>document.querySelector('[aria-label="原值"]')?.value===key,finalRow);
    await page.locator('.ow-viewport canvas').scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(output,'b39-write-read.png')});
    if (cancellation) {
      await page.getByRole('tab',{name:'成果与方法',exact:true}).click();
      await page.getByRole('tab',{name:'测试记录',exact:true}).click();
      await page.getByLabel('记录来源').selectOption('center');
      await page.getByRole('button',{name:/B39 蓝黄单换门或值的大写入为何在联合替换时缩小/}).click();
      await page.getByText('逐题结果与下载',{exact:true}).click();
      await page.getByRole('button',{name:'读取逐题结果',exact:true}).click();
      await page.locator('.tr-detail summary').filter({hasText:original}).click();
      await page.getByRole('button',{name:'在 3D 中回放本题',exact:true}).click();
      await page.waitForFunction(expected=>{
        const q=new URLSearchParams(location.search);
        return q.get('observeArchive')===expected.identity&&document.querySelector('[aria-label="实测原题"]')?.value===expected.original;
      },{identity,original});
      cancellation.fromRecord=original;
    }
    assert.equal(first.position,second.position);
    assert.equal(first.token,second.token);
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(output,'browser-check.json'),JSON.stringify({first,second,calibration,cancellation,errors,permalink:page.url()},null,2));
  } finally {
    await browser.close();
  }
}
check().catch(e=>{console.error(e);process.exitCode=1;});
