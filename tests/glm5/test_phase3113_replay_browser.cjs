const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

const [origin, output] = process.argv.slice(2);
const server = '/api/research/workspace/private/archives/';

async function run() {
  const chrome = await chromium.launchPersistentContext(path.join(output, 'browser-profile'), {
    executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true,
    viewport: { width: 1440, height: 1000 },
    args: ['--disable-background-networking', '--disable-component-update', '--disable-crash-reporter'],
  });
  const page = await chrome.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.setDefaultTimeout(15000);
  try {
    await page.route('**/*', route=>new URL(route.request().url()).origin===origin?route.continue():route.abort());
    await page.goto(origin);
    const controls = page.getByRole('group', { name: '实测研究回放' });
    await controls.getByText(/留出预测未过门/).waitFor();
    await page.locator('.ow-viewport canvas').waitFor();
    assert.equal(await controls.getByLabel('实测原题').locator('option').count(), 352);
    const head = await controls.getByLabel('目标区概率').textContent();
    assert.equal(Number(head), Math.fround(0.8959311));
    await controls.getByRole('button', { name: '写入差' }).click();
    await page.getByText('B26 选源写入差 -2', {exact:true}).waitFor();
    await controls.getByRole('button', { name: 'B36 八单元' }).click();
    await page.waitForFunction(() => document.querySelector('[aria-label="3D 神经元读数"]')?.textContent === '0.25');
    await controls.getByLabel('实测 MLP 数值').selectOption('mlp_gate');
    await page.waitForFunction(() => document.querySelector('[aria-label="3D 神经元读数"]')?.textContent === '-0.0625');
    await controls.getByLabel('实测 MLP 数值').selectOption('mlp_activation');
    await page.getByLabel('输入原生编号').fill('B36/U0');
    await page.getByRole('button', {name:'定位对象',exact:true}).click();
    await page.waitForFunction(() => document.querySelector('[aria-label="3D 神经元读数"]')?.textContent === '无');
    await controls.getByRole('button', { name: 'B36 八单元' }).click();
    await page.waitForFunction(() => document.querySelector('[aria-label="3D 神经元读数"]')?.textContent === '0.25');
    await controls.getByText('结果与缺测', { exact: true }).click();
    await controls.getByText('6.038', { exact: true }).waitFor();
    await page.screenshot({ path: path.join(output, 'source-3d.png') });

    const res = await page.request.get(origin + server + 'phase3113-binding-relay');
    assert.ok(res.ok());
    const relay = await res.json();
    const query = new URLSearchParams({ wb: '1', lens: 'spatial', view: 'graph', gview: 'structure',
      snapshot: relay.snapshot, observeMode: 'archive', observeArchive: relay.id,
      sblock: '16', smodule: 'hs', sindex: '0', observeOverview: '0' });
    await page.goto(origin + '/?' + query);
    await controls.getByText(/预期 red · 实答 blue/).waitFor();
    assert.equal(await controls.getByLabel('实测原题').locator('option').count(), 384);
    const blockUrl = origin + server + relay.id + '/blocks/23?row=relay';
    const field = await (await page.request.get(blockUrl)).json();
    const valueBits = Buffer.from(field.fields.residual_output, 'base64').readUInt16LE(0);
    const expected = new Float32Array(Uint32Array.of(valueBits << 16).buffer)[0];
    await controls.getByRole('button', { name: 'B23 出块残差' }).click();
    await page.getByRole('region', { name: '对象详情' }).getByText(String(expected), { exact: true }).waitFor();
    await controls.getByText('结果与缺测', { exact: true }).click();
    await controls.getByText(/档案 75\/96、48\/96/).waitFor();
    await page.screenshot({ path: path.join(output, 'relay-3d.png') });

    await page.getByRole('tab', { name: '成果与方法', exact: true }).click();
    await page.getByRole('tab', { name: '测试记录', exact: true }).click();
    await page.getByLabel('记录来源').selectOption('center');
    await page.getByRole('button', {name:/对象颜色与档案选源/}).first().click();
    await page.getByText('逐题结果与下载', { exact: true }).click();
    await page.getByRole('button', { name: '读取逐题结果', exact: true }).click();
    await page.locator('.tr-detail summary').filter({hasText:/discovery-000-000/}).click();
    await page.getByRole('button', { name: '在 3D 中回放本题', exact: true }).click();
    await page.waitForFunction(() => document.querySelector('[aria-label="实测原题"]')?.value === 'discovery-000-000');
    assert.deepEqual(errors, []);
    await fs.writeFile(path.join(output, 'browser-check.json'), JSON.stringify({
      sourceCase: 'csr-heldout_frame-query_swap-021-1', sourceMass: Number(head), receiverDeltaA: 0.25,
      relayCase: relay.caseId, relayBlock: 23, relayNativeCoordinate0: expected, tokenId: field.tokenId,
      recordsReturnCase: 'discovery-000-000', missingUnit: 'B36/U0', errors,
    }, null, 2));
  } catch (error) {
    await page.screenshot({ path: path.join(output, 'browser-debug.png') }).catch(() => {});
    await fs.writeFile(path.join(output, 'browser-debug.json'), JSON.stringify({
      url: page.url(), errors, body: (await page.locator('body').innerText().catch(() => '')).slice(0, 8000),
    }, null, 2));
    throw error;
  } finally {
    await chrome.close();
  }
}

run().catch(error => { console.error(error); process.exitCode = 1; });
