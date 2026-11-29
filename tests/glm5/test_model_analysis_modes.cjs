'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.PLAYWRIGHT_CORE || 'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
const {checkedDir} = require('../../frontend/electron/storagePolicy');
const pathRun = require('../../deploy/workspace_data/path-example.json');
const headRun = require('../../deploy/workspace_data/head.json');
const featureRun = require('../../deploy/workspace_data/b23.json');

const out = checkedDir(path.join(__dirname,'result/model_analysis_modes'), 16 * 2**20);
const scratch = checkedDir(path.join(__dirname,'../glm5_temp'), 160 * 2**20);
const temporary = fs.mkdtempSync(path.join(scratch,'analysis-modes-'));
const entry = path.resolve(__dirname,'../../research/glm5/docs/previews/model-analysis-modes/index.html');
const report = {passed:false, checks:[], errors:[], external:[]};

function bf16(encoded, index) {
  const raw = Buffer.from(encoded,'base64');
  const word = Buffer.alloc(4);
  word.writeUInt16LE(raw.readUInt16LE(index * 2), 2);
  return word.readFloatLE();
}

async function verify() {
  process.env.TMP = process.env.TEMP = process.env.TMPDIR = temporary;
  let browser;
  try {
    browser = await chromium.launch({executablePath:process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless:true});
    const page = await browser.newPage({viewport:{width:1360,height:900},locale:'zh-CN'});
    page.setDefaultTimeout(3500);
    page.on('pageerror', error => report.errors.push(error.message));
    page.on('requestfailed', request => report.errors.push(request.url()));
    await page.route(/^https?:/, route => { report.external.push(route.request().url()); return route.abort(); });
    const read = selector => page.locator(selector).innerText();
    const match = async (selector, expression) => assert.match(await read(selector), expression);
    const click = selector => page.locator(selector).click();
    const mode = value => click(`[data-mode="${value}"]`);
    const tab = value => click(`[data-tab="${value}"]`);
    const tool = value => click(`[data-tool="${value}"]`);
    const site = value => page.locator('#site').selectOption(String(value));
    const go = async value => { await page.locator('#address').fill(value); await page.locator('#address').press('Enter'); };
    const screenshot = (name, fullPage = false) => page.screenshot({path:path.join(out,name+'.png'),fullPage});
    const sameScene = () => page.evaluate(() => window.originalScene === document.getElementById('scene'));
    const sceneImage = async () => {
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      return page.locator('#scene').evaluate(canvas => canvas.toDataURL());
    };
    await page.goto(pathToFileURL(entry).href);
    await page.evaluate(() => { window.originalScene = document.getElementById('scene'); });
    assert.equal(await page.locator('[data-mode]').count(), 3);
    assert.equal(await page.locator('[data-tab]').count(), 4);
    const rect = await page.locator('#scene').boundingBox();
    assert.ok(rect.width > 1200 && rect.height > 500, JSON.stringify(rect));
    await match('#source', /历史采样/);
    await match('#coord', /B36\/U2429/);
    const at = position => bf16(pathRun.mlp, position * pathRun.mlpShape[1] + 2429);
    assert.ok((await read('#reading')).includes(String(at(3))));
    assert.ok(await page.getByRole('button',{name:'运行新输入'}).isDisabled());
    await screenshot('live');
    const colored = await sceneImage();
    await click('#structure');
    assert.notEqual(await sceneImage(), colored);
    await click('#structure');
    const x = rect.x + rect.width * .5, y = rect.y + rect.height * .55;
    await page.mouse.move(x,y);
    await page.mouse.down();
    await page.mouse.move(x+80,y+18,{steps:6});
    await page.mouse.up();
    assert.notEqual(await sceneImage(), colored);
    await click('#reset');
    assert.equal(await sceneImage(), colored);
    const bytes = Buffer.from(pathRun.mlp, 'base64');
    const word = Buffer.alloc(4);
    const abs = Float32Array.from({length:bytes.length / 2}, (_, i) => {
      word.writeUInt16LE(bytes.readUInt16LE(i * 2), 2);
      return Math.abs(word.readFloatLE());
    }).sort();
    const pickedUnit = 2416;
    const pickedValue = bf16(pathRun.mlp, 3 * pathRun.mlpShape[1] + pickedUnit);
    const limit = abs[Math.ceil(abs.length * .98) - 1];
    const amplitude = Math.asinh(3 * Math.min(1, Math.abs(pickedValue) / limit)) / Math.asinh(3);
    const scale = Math.min(rect.width / 850, rect.height / 320);
    const a = -97.5, b = 49.875, yaw = -.52, pitch = .49;
    await page.mouse.click(
      rect.x + rect.width * .718 + scale * (Math.cos(yaw) * a - Math.sin(yaw) * b),
      rect.y + rect.height * .55 + scale * (Math.sin(pitch) * (Math.sin(yaw) * a + Math.cos(yaw) * b) - Math.cos(pitch) * (4 + 38 * amplitude))
    );
    await match('#coord', /U2416/);
    assert.ok((await read('#reading')).includes(String(pickedValue)));
    await go('B36/U2429');
    await click('[data-zoom="1.16"]');
    assert.notEqual(await sceneImage(), colored);
    await click('#reset');
    await click('#fullscreen');
    assert.ok((await page.locator('#scene').boundingBox()).height > rect.height);
    await page.keyboard.press('Escape');
    await site(0);
    assert.ok((await read('#reading')).includes(String(at(0))));
    await mode('feature');
    assert.ok(await sameScene());
    await match('#coord', /B36\/U2429/);
    await mode('live');
    await page.locator('#kind').selectOption('H');
    await match('#coord', /B36 · Head 总览/);
    await page.locator('#kind').selectOption('U');
    await tab('plugin');
    assert.equal(await page.locator('[data-tool]').count(), 4);
    await tool('HiddenState');
    await click('[data-plot=curve]');
    await match('#plot-title', /层间 RMS/);
    await click('#close-plot');
    await click('#manage');
    await page.locator('#extra').check();
    await page.getByRole('button',{name:'关闭插件管理'}).click();
    await tool('分布统计');
    await match('#panel', /按符号计数/);
    await page.getByRole('button',{name:'管理插件'}).click();
    await page.locator('#extra').uncheck();
    await page.getByRole('button',{name:'关闭插件管理'}).click();
    assert.equal(await page.locator('[data-tool]').count(), 4);
    report.checks.push('同一个大三维视口，结构/实测、转动/缩放/复位、全屏、换 token 与 BF16 原值、常驻插件和按需管理');

    await mode('archive');
    await page.locator('#query').fill('B26/H36');
    await page.locator('#method').selectOption('原生观察');
    const record = '[data-record="p2983-confirm-000-02"]';
    await click(record);
    await match('#panel', /silver/);
    await click('#replay');
    await match('#coord', /B26\/H36\/D0/);
    const row = headRun.rows.find(item => item.caseId === 'confirm-000-02');
    const headVal = number => bf16(row.blocks[26].fields.head_z, number);
    assert.ok((await read('#reading')).includes(`${headVal(0)} · token #${row.position} · ID ${row.tokenId}`));
    await tab('plugin');
    await match('#panel', /128 个分量/);
    await match('#panel', /34\.14%/);
    await screenshot('head');
    await click('[data-plot=heat]');
    await page.locator('#plot').press('End');
    assert.ok((await read('#reading')).includes(String(headVal(127))));
    await match('#coord', /H36\/D127/);
    await click('#close-plot');
    await click('#head-overview');
    await match('#coord', /Head 总览/);
    await click('#head-overview');
    await tab('evidence');
    await match('#panel', /confirm-000-02/);
    await match('#panel', /最大行注意力落在第 4 行/);
    await tab('task');
    await screenshot('archive');
    await click('#back-search');
    assert.equal(await page.locator('#method').inputValue(), '原生观察');
    assert.equal(await page.locator('#query').inputValue(), 'B26/H36');
    await mode('live');
    await click('#pick-record');
    await click(record);
    await page.getByRole('button',{name:'把原题填入实时模式'}).click();
    assert.match(await page.locator('#prompt').inputValue(), /BEGIN/);
    await match('#coord', /H36\/D127/);
    report.checks.push('检索与返回保留条件，同一道原题的 Head 128 通道和两端原值、注意力与反例，原题可填入实时草稿');

    await mode('feature');
    assert.ok(await sameScene());
    await match('#coord', /H36\/D127/);
    await click('#feature-sample');
    await match('#coord', /B23\/U7708/);
    await match('#panel', /1\/4.*0\/4/);
    await site(1);
    const exampleRow = featureRun.rows[1];
    const unit = number => bf16(exampleRow.blocks[23].fields.mlp_activation, number);
    assert.ok((await read('#reading')).includes(String(unit(7708))));
    await screenshot('feature');
    await click('#feature-sample');
    await match('#plot-caption', /17,408/);
    await page.locator('#plot').press('End');
    await match('#coord', /U17407/);
    assert.ok((await read('#reading')).includes(String(unit(17407))));
    await go('B23/U17408');
    await match('#loc-error', /超出/);
    await go('B0/H0/D127');
    await match('#coord', /B0\/H0\/D127/);
    await tab('object');
    await match('#panel', /当前部件未附/);
    await page.locator('#layer').selectOption('39');
    await match('#coord', /B39\/H0\/D127/);
    await page.locator('#model').selectOption('Qwen3-4B');
    await tab('plugin');
    await tool('Logit Lens');
    await click('[data-plot=lens]');
    await match('#plot-caption', /独立测试汇总/);
    assert.ok(await sameScene());
    report.checks.push('同部件正负样本和留出反例，全层 MLP 尾单元、非法和缺测地址、模型切换及独立 Logit Lens 汇总');

    await page.setViewportSize({width:390,height:844});
    await page.goto(pathToFileURL(entry).href);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await screenshot('mobile', true);
    await mode('feature');
    await click('#feature-sample');
    await match('#coord', /B23\/U7708/);
    assert.deepEqual(report.errors, []);
    assert.deepEqual(report.external, []);
    report.checks.push('窄屏无横向溢出，file:// 离线加载，无外部请求及脚本错误');
    report.passed = true;
  } catch (error) {
    report.errors.push(error.stack);
    throw error;
  } finally {
    await browser?.close();
    fs.writeFileSync(path.join(out,'review.json'), JSON.stringify(report,null,2) + '\n');
    const resolved = fs.realpathSync.native(temporary);
    assert.equal(path.dirname(resolved), fs.realpathSync.native(scratch));
    fs.rmSync(resolved,{force:true,recursive:true});
  }
}

verify().then(() => console.log(report)).catch(error => { console.error(error); process.exitCode = 1; });
