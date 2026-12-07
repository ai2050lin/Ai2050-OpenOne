'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {checkedDir} = require('../../frontend/electron/storagePolicy');
const {chromium} = require(process.env.PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

const displayUrl = process.env.AI2050_QWEN14_DISPLAY_URL;
const base = displayUrl || 'http://127.0.0.1:5098';
const snapshot = '1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce';
const lateRun = 'QWEN14-GOODFIRE-B28-B39-20261113-v2';
const root = `${base}/api/research/workspace/models/${snapshot}/mlp-atlas`;
const directory = displayUrl ? 'qwen14_goodfire_3d_display' : 'qwen14_goodfire_3d';
const out = checkedDir(path.join(__dirname, 'result', directory), 40*2**20, '14B 普查验收');
const scratch = checkedDir(path.join(__dirname, '../gpt5_temp', directory), 160*2**20, '浏览器缓存');

async function verify() {
  const profile = fs.mkdtempSync(path.join(scratch, 'chromium-'));
  process.env.TEMP = process.env.TMP = profile;
  let browser;
  const report = {passed:false, checks:[], pageErrors:[]};
  try {
    browser = await chromium.launch({headless:true,
      executablePath:process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
      args:['--enable-unsafe-swiftshader']});
    const page = await browser.newPage({viewport:{width:1440,height:980}, locale:'zh-CN'});
    page.setDefaultTimeout(20000);
    page.on('pageerror', error=>report.pageErrors.push(error.message));
    await page.route('**/*', route=>new URL(route.request().url()).origin===base ? route.continue() : route.abort());
    const direct = (layer, unit) => `${base}/workbench?wb=1&lens=spatial&view=graph&observeMode=features`+
      `&observeTab=plugin&observePlugin=mlp&observeMlpCategory=goodfire&snapshot=${snapshot}`+
      `&sblock=${layer}&smodule=mlp&sindex=${unit}`;
    const selectedLayer = page.getByLabel('当前模型层', {exact:true});
    const result = page.getByRole('region', {name:'当前观察结果'});
    const reportPanel = page.getByRole('region', {name:'Goodfire 神经元分析'});
    const raw = page.getByLabel('3D 神经元读数', {exact:true});
    const get = async url => {
      const response = await page.request.get(url);
      assert.ok(response.ok(), `${response.status()} ${url}`);
      return response.json();
    };
    const expectValue = async value => {
      await raw.filter({hasText:new RegExp(`^${String(value).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}$`)}).waitFor();
      assert.equal(await raw.innerText(), String(value));
    };

    const entries = (await get(root)).runs;
    const late = entries.find(entry=>entry.run===lateRun);
    const query = new URLSearchParams({run:late.run, revision:late.revision});
    const card = await get(`${root}/39/units/17407?${query}`);
    const fakeEmpty = route=>route.fulfill({json:{schema:'workspace_mlp_atlas.v1', snapshot, runs:[]}});
    await page.route(root, fakeEmpty);
    await page.goto(direct(40,17407));
    await result.getByText(/当前中心未提供此模型快照的 Goodfire 普查档案/).waitFor();
    await expectValue('无');
    await page.unroute(root, fakeEmpty);
    await result.getByRole('button', {name:'重新读取'}).click();
    await result.getByText('17,408 个单元', {exact:true}).waitFor();
    report.checks.push('空目录显示原因，重新读取后恢复真实档案');

    assert.equal(await selectedLayer.inputValue(),'40');
    await reportPanel.getByRole('heading', {name:/B39\/U17407/}).waitFor();
    await reportPanel.getByText('候选语境关联', {exact:true}).waitFor();
    await expectValue(card.stats.A.std);
    await page.locator('.aw-canvas canvas').first().waitFor();
    await page.screenshot({path:path.join(out,'b39-u17407.png')});
    await result.getByLabel('普查着色量').selectOption('mean');
    await expectValue(card.stats.A.mean);
    await reportPanel.getByRole('button',{name:'在 3D 显示此位置'}).first().click();
    await expectValue(card.poles[0].value);
    await page.getByText(/MLP · 门控后激活 A/).waitFor();
    report.checks.push('第 40 层 B39/U17407 的标准差、均值与留出语境原值均与 API 一致');

    await page.getByRole('button',{name:'原生单元',exact:true}).click();
    const full = page.getByRole('region',{name:'全屏原生单元'});
    await full.getByRole('region',{name:'原生全场读数'}).locator('canvas').waitFor();
    await full.getByText('17,408 个单元',{exact:true}).waitFor();
    await page.getByRole('button',{name:'3D 与控制台',exact:true}).click();
    await expectValue(card.poles[0].value);
    await page.getByRole('button',{name:'退出全屏（Esc）',exact:true}).click();
    report.checks.push('进入原生单元网格再回到 3D，保留 B39/U17407 和留出语境读数');

    await selectedLayer.selectOption('29');
    const versions = result.getByLabel('普查归档运行');
    await result.getByText('17,408 个单元', {exact:true}).waitFor();
    if (displayUrl) assert.equal(await versions.count(),0);
    else await versions.selectOption(lateRun);
    await selectedLayer.selectOption('28');
    await result.getByText('17,408 个单元', {exact:true}).waitFor();
    await selectedLayer.selectOption('18');
    await result.getByText('第 18 层（B17）没有可读取的 Goodfire 普查档案。', {exact:true}).waitFor();
    assert.equal(await page.getByText(/MLP · 门控后激活 A/).count(),0);
    report.checks.push(displayUrl ? '显示包支持第 28、29 层，第 18 层保留空状态' :
      '第 29 层可选重叠版本，第 28 层可读，第 18 层不借用其他块数据');
    assert.deepEqual(report.pageErrors, []);
    report.passed = true;
  } finally {
    await browser?.close();
    fs.writeFileSync(path.join(out, 'browser-check.json'), JSON.stringify(report, null, 2)+'\n');
    const target = fs.realpathSync.native(profile);
    assert.equal(path.dirname(target), fs.realpathSync.native(scratch));
    fs.rmSync(target, {recursive:true, force:true});
  }
  console.log(report.checks.join('\n'));
}

verify().catch(error=>{console.error(error); process.exitCode=1;});
