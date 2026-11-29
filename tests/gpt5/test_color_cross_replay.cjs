const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

async function main() {
  const [origin, output, runDir] = process.argv.slice(2);
  const rows = (await fs.readFile(path.join(runDir, 'case_results.jsonl'), 'utf8')).trim()
    .split(/\r?\n/).map(line => JSON.parse(line));
  const api = origin + '/api/research/workspace/private/archives/phase3122-cross-colors';
  const browser = await chromium.launchPersistentContext(path.join(output, 'browser-profile'), {
    executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true,
    viewport: { width: 1520, height: 1000 }, args: ['--disable-background-networking','--disable-crash-reporter'],
  });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/*', route => new URL(route.request().url()).origin === origin ? route.continue() : route.abort());
    const get = async url => {
      const response = await page.request.get(url);
      assert.ok(response.ok(), url);
      return response.json();
    };
    await page.goto(origin);
    const viewer = page.getByRole('group', { name: '跨颜色原题回放' });
    await viewer.waitFor();
    const index = await get(api);
    assert.equal(index.study.cases.length, rows.length);
    const first = rows.find(r => r.case_id === index.caseId);
    const record = { cases: rows.length, first: first.case_id, token: index.rows[0].tokenId,
      position: index.rows[0].position, measurements: [] };
    const selectCase = async row => {
      await viewer.getByLabel('色对', {exact:true}).selectOption(row.palette);
      await viewer.getByLabel('实测原题', {exact:true}).selectOption(row.case_id);
      await viewer.getByText('目标 ' + row.target + ' · 实答 ' + (row.free_text || '无'), {exact:true}).waitFor();
    };
    const fieldFor = (row, block, key) => get(api + '/blocks/' + block + '?row=' + key + '&case=' + encodeURIComponent(row.case_id));
    const measured = [first, ...rows].find(r => r.native_file);
    if (measured) {
      await selectCase(measured);
      const item = await get(api + '?case=' + encodeURIComponent(measured.case_id));
      assert.equal(item.text, measured.input);
      assert.deepEqual(item.study.effects, measured.effects);
      await viewer.getByLabel('部件', {exact:true}).selectOption('B26/H36');
      const head = await fieldFor(measured, 26, 'clean');
      const vector = Buffer.from(head.fields.head_z, 'base64');
      assert.equal(vector.length, 256);
      const word = Buffer.alloc(4);
      word.writeUInt16LE(vector.readUInt16LE(254), 2);
      const channelValue = word.readFloatLE(0);
      if (!await page.getByLabel('3D Head 通道', {exact:true}).isVisible()) {
        await page.getByRole('button', {name:'参数、特征与证据',exact:true}).click();
      }
      await page.getByLabel('3D Head 通道', {exact:true}).selectOption('127');
      await page.waitForFunction(v => document.querySelector('[aria-label="Head 通道原值"]')?.textContent === String(v), channelValue);
      record.measurements.push({case: measured.case_id, head: 36, layer: 26, channels: 128, channel: 127, value: channelValue});
      await page.locator('.ow-viewport canvas').scrollIntoViewIfNeeded();
      await page.screenshot({path: path.join(output, 'cross-color-head-3d.png')});
      for (const [b, unit] of [[36, 1526], [39, 16269]]) {
        await viewer.getByLabel('部件', {exact:true}).selectOption('B' + b + '/U' + unit);
        for (const key of ['clean', 'donor']) {
          await viewer.getByLabel('原值', {exact:true}).selectOption(key);
          const field = await fieldFor(measured, b, key);
          assert.equal(field.position, item.rows[0].position);
          assert.equal(field.tokenId, item.rows[0].tokenId);
          const i = field.mlpIndices.indexOf(unit);
          assert.ok(i >= 0);
          const values = {};
          for (const name of ['mlp_gate','mlp_value','mlp_activation']) {
            const value = Buffer.from(field.fields[name], 'base64').readFloatLE(4*i);
            await viewer.getByLabel('MLP 数值', {exact:true}).selectOption(name);
            await page.waitForFunction(v => document.querySelector('[aria-label="3D 神经元读数"]')?.textContent === String(v), value);
            values[name] = value;
          }
          record.measurements.push({case: measured.case_id, layer: b, unit, key, values});
        }
      }
      await viewer.getByText('逐题干预与跨色结果', {exact:true}).click();
      const restore = viewer.getByRole('row').filter({hasText:'原生恢复'});
      await restore.getByText(String(measured.effects['B39/U16269'].restore), {exact:true}).waitFor();
      await page.locator('.ow-viewport canvas').scrollIntoViewIfNeeded();
      await page.screenshot({path: path.join(output, 'cross-color-3d.png')});
      record.permalink = page.url();
      const partnerColor = rows.find(r => r.palette !== measured.palette &&
                                           r.case_id.slice(0, r.case_id.lastIndexOf('-')) ===
                                           measured.case_id.slice(0, measured.case_id.lastIndexOf('-')));
      await viewer.getByLabel('色对', {exact:true}).selectOption(partnerColor.palette);
      await viewer.getByLabel('实测原题', {exact:true}).locator('option:checked').filter({hasText:partnerColor.case_id}).waitFor({state:'attached'});
      record.sameQuestion = partnerColor.case_id;
      await selectCase(measured);
      await viewer.getByLabel('部件', {exact:true}).selectOption('B26/H36');
      const opposite = item.study.oppositeEffect['B26/H36'];
      if (opposite && opposite !== measured.case_id) {
        await viewer.getByRole('button',{name:'查看该部件反向作用原题'}).click();
        await viewer.getByLabel('实测原题', {exact:true}).locator('option:checked').filter({hasText:opposite}).waitFor({state:'attached'});
        const arm = rows.find(r=>r.case_id===opposite).effects['B26/H36'];
        assert.ok(arm.matched && arm.edit>arm.control);
        record.counterexample = opposite;
      }
      const reversal = rows.find(r=>r.palette==='蓝黄' && r.target==='蓝' && r.native_file);
      if (reversal) {
        await selectCase(reversal);
        await viewer.getByLabel('部件', {exact:true}).selectOption('B39/group');
        const summary = viewer.getByText('逐题干预与跨色结果', {exact:true});
        if (!await summary.evaluate(el=>el.closest('details').open)) await summary.click();
        const comparison = viewer.getByRole('table',{name:'同一颜色方向的跨句式结果'});
        const details = JSON.parse(await fs.readFile(path.join(runDir,'specificity.json'),'utf8'));
        const means = [];
        for (const [key,label] of [['confirm','确认句式'],['heldout_frame','留出句式']]) {
          const cell = details['B39/group'].cells[key+'蓝黄'];
          const tableRow = comparison.getByRole('row').filter({hasText:label});
          await tableRow.getByText(cell.mean.toFixed(3),{exact:true}).waitFor();
          means.push(cell.mean);
        }
        record.crossFrame = {case:reversal.case_id,site:'B39/group',target:'蓝',rival:'黄',means};
        await page.screenshot({path:path.join(output,'cross-color-blue-yellow-3d.png')});
      }
    }
    const missing = rows.find(r => r.missing);
    if (missing) {
      await selectCase(missing);
      await viewer.getByText('干预原值 · 无（' + missing.missing + '）', {exact:true}).waitFor();
      record.missingCase = missing.case_id;
    }
    assert.deepEqual(errors, []);
    await fs.writeFile(path.join(output, 'browser-check.json'), JSON.stringify({...record, errors}, null, 2));
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
