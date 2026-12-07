const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { checkedDir } = require('../../frontend/electron/storagePolicy');
const { chromium, _electron, request } = require(process.env.AI2050_PLAYWRIGHT_CORE || 'playwright-core');

const center = 'https://server.ai2050.com';
const snapshot = '1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce';
const query = `wb=1&lens=spatial&view=graph&gview=structure&observeMode=features&snapshot=${snapshot}`;
const result = path.resolve(__dirname, 'result/model-analysis-fix-release');

function bf16(encoded, index) {
  const source = Buffer.from(encoded, 'base64');
  const value = Buffer.alloc(4);
  value.writeUInt16LE(source.readUInt16LE(index * 2), 2);
  return value.readFloatLE();
}

async function verifyWorkspace(page, entry, json, output, report) {
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.setDefaultTimeout(15000);
  const scene = page.getByRole('region', { name: '模型运行 3D 场景' });
  const popup = scene.getByRole('region', { name: '对象详情', exact: true });
  const layer = scene.getByLabel('当前模型层', { exact: true });
  const canvas = scene.locator('.ow-viewport canvas');
  const params = () => new URL(page.url()).searchParams;
  const sample = () => scene.locator('.ow-sample-label').innerText();

  async function pick({ block, unit, part, label, id, zone, columns, rows }) {
    await page.goto(entry);
    await scene.getByLabel('当前模型层').waitFor();
    assert.equal(await layer.inputValue(), 'all');
    assert.equal(params().get('observeArchive'), null);
    await layer.selectOption(String(block + 1));
    await scene.getByLabel('空间视角').selectOption('top');
    assert.equal(await popup.count(), 0);
    const box = await canvas.boundingBox();
    assert.ok(box);
    const [left, right, back, front] = zone;
    const x = left + (right - left) * (unit % columns + 0.5) / columns;
    const z = back + (front - back) * (Math.floor(unit / columns) + 0.5) / rows;
    const yaw = -0.25, pitch = 1.2, y = 20;
    const scale = Math.min(box.width / 1060, box.height / 500);
    const px = box.x + box.width * 0.455 + (x * Math.cos(yaw) - z * Math.sin(yaw)) * scale;
    const py = box.y + box.height * 0.52 - (y * Math.cos(pitch) - (x * Math.sin(yaw) + z * Math.cos(yaw)) * Math.sin(pitch)) * scale;
    await page.mouse.move(px, py);
    await scene.locator('.aw-tip').getByText(label, { exact: true }).waitFor();
    await page.mouse.click(px, py);
    await popup.getByText(label, { exact: true }).waitFor();
    assert.equal(params().get('observeArchive'), id);
    assert.equal(params().get('smodule'), part);
    assert.equal(params().get('observeMode'), 'archive');
    assert.equal(await layer.inputValue(), String(block + 1));
    console.log(`${label} 单次画布点击已进入归档 ${id}`);
  }

  const checkValue = async (label, value) => {
    await popup.getByLabel(label, { exact: true }).getByText(String(value), { exact: true }).waitFor();
  };
  const head = { block:26, unit:36, part:'attn', label:'B26/H36', id:'head', zone:[-8,143,-147,-34], columns:8, rows:5 };
  await pick(head);
  const condition = scene.locator('select[aria-label="归档样本"]:visible').first();
  await condition.waitFor();
  const headRow = await condition.inputValue();
  const headData = await json(`/api/research/workspace/archives/head/blocks/26?row=${encodeURIComponent(headRow)}`);
  assert.equal(headData.partialHead, head.unit);
  assert.equal(headData.snapshot, snapshot);
  assert.equal(headData.block, head.block);
  assert.equal(headData.row, headRow);
  const headSample = await sample();
  await checkValue('3D Head 通道读数', bf16(headData.fields.head_z, 0));
  await popup.getByRole('button', { name: '参数、特征与证据' }).click();
  await popup.getByLabel('3D Head 通道', { exact: true }).selectOption('1');
  await checkValue('Head 通道原值', bf16(headData.fields.head_z, 1));
  assert.equal(await layer.inputValue(), '27');
  assert.equal(await condition.inputValue(), headRow);
  assert.equal(await sample(), headSample);
  report.head = { archive:head.id, run:headData.run, layer:27, row:headRow, sample:headSample,
    Z_D0:bf16(headData.fields.head_z, 0), Z_D1:bf16(headData.fields.head_z, 1), canvas_clicks:1 };
  await page.screenshot({ path: path.join(output, `${report.surface}-B26-H36.png`) });

  const columns = Math.ceil(Math.sqrt(17408 * 1.6));
  const mlp = { block:23, unit:7708, part:'mlp', label:'B23/U7708', id:'b23', zone:[-8,491,31,203], columns, rows:Math.ceil(17408 / columns) };
  await pick(mlp);
  const documents = scene.getByLabel('3D 归档读出位置', { exact: true });
  await documents.waitFor();
  assert.equal(await documents.inputValue(), 'positive');
  await checkValue('3D 神经元读数', 0.58984375);
  await documents.selectOption('negative');
  const mlpData = await json('/api/research/workspace/archives/b23/blocks/23?row=negative');
  assert.equal(mlpData.snapshot, snapshot);
  assert.equal(mlpData.block, mlp.block);
  assert.equal(mlpData.row, 'negative');
  const activation = bf16(mlpData.fields.mlp_activation, mlp.unit);
  await checkValue('3D 神经元读数', activation);
  const document = await sample();
  assert.match(document, /wikipedia-en:4073941.*token 598/);
  await scene.getByRole('button', { name: '原生单元', exact: true }).click();
  await scene.getByRole('region', { name: '全屏原生单元' }).waitFor();
  assert.equal(await scene.getByLabel('全屏归档读出位置', { exact: true }).inputValue(), 'negative');
  assert.equal(await scene.getByLabel('原生单元模型块', { exact: true }).inputValue(), '23');
  await scene.getByRole('button', { name: '3D 与控制台', exact: true }).click();
  assert.equal(await layer.inputValue(), '24');
  assert.equal(await documents.inputValue(), 'negative');
  assert.equal(await sample(), document);
  await checkValue('3D 神经元读数', activation);
  report.mlp = { archive:mlp.id, run:mlpData.run, layer:24, row:'negative', sample:document,
    activation, canvas_clicks:1 };
  await page.screenshot({ path: path.join(output, `${report.surface}-B23-U7708.png`) });
  assert.deepEqual(errors, []);
}

async function run() {
  const output = checkedDir(result, 80 * 2 ** 20, '模型分析正式验收');
  const scratch = checkedDir(path.resolve(__dirname, '../gpt5_temp/model-analysis-fix-release'), 240 * 2 ** 20, '浏览器缓存');
  const executablePath = process.argv[2];
  const surface = executablePath ? 'windows' : 'web';
  const profile = fs.mkdtempSync(path.join(scratch, `${surface}-`));
  const report = { surface, center, checked_at:new Date().toISOString(), passed:false };
  let browser, app, page, api;
  try {
    const env = { ...process.env, TEMP:profile, TMP:profile, TMPDIR:profile };
    let entry = `${center}/workbench?${query}`;
    if (executablePath) {
      const appEnv = { ...env, AI2050_STORAGE_ROOT:profile, AI2050_CLIENT_SERVER:center,
        AI2050_HOME:path.join(profile, 'node-home') };
      delete appEnv.ELECTRON_RUN_AS_NODE;
      app = await _electron.launch({ executablePath:path.resolve(executablePath), env:appEnv, timeout:45000 });
      page = await app.firstWindow();
      await page.waitForURL(/app\.asar\/dist\/index\.html/);
      await page.setViewportSize({ width:1536, height:1050 });
      const actual = await app.evaluate(({ app }) => ({ version:app.getVersion(), packaged:app.isPackaged }));
      assert.deepEqual(actual, { version:'1.0.29', packaged:true });
      report.version = actual.version;
      entry = `${page.url().split(/[?#]/)[0]}?${query}`;
    } else {
      browser = await chromium.launchPersistentContext(profile, { headless:true,
        executablePath:process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
        viewport:{width:1536,height:1050}, args:['--disable-background-networking','--no-first-run'], env });
      page = await browser.newPage();
    }
    api = await request.newContext();
    const json = async url => {
      const response = await api.get(center + url, { timeout:15000 });
      assert.ok(response.ok(), `HTTP ${response.status()} ${url}`);
      return response.json();
    };
    assert.equal((await json('/api/fleet/state')).external_participation, false);
    await verifyWorkspace(page, entry, json, output, report);
    assert.equal((await json('/api/fleet/state')).external_participation, false);
    report.external_participation = false;
    report.passed = true;
  } catch (error) {
    report.error = error.message;
    if (page) await page.screenshot({ path:path.join(output, `${surface}-failure.png`) }).catch(() => {});
    throw error;
  } finally {
    fs.writeFileSync(path.join(output, `${surface}-acceptance.json`), JSON.stringify(report, null, 2) + '\n');
    if (api) await api.dispose();
    if (app) await app.close();
    if (browser) await browser.close();
    const target = fs.realpathSync.native(profile);
    assert.equal(path.dirname(target), fs.realpathSync.native(scratch));
    fs.rmSync(target, { recursive:true, force:true, maxRetries:3 });
  }
  console.log(JSON.stringify(report));
}

if (require.main === module) run().catch(error => { console.error(error); process.exitCode = 1; });
module.exports = { verifyWorkspace, query };
