const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');

const [host, result, profile, chrome] = process.argv.slice(2);
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE || 'playwright-core');
const snapshot = '1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce';
const start = host + '/?wb=1&lens=spatial&view=graph&gview=structure&observeMode=features&snapshot=' + snapshot;
const endpoint = host + '/api/research/workspace/models/' + snapshot + '/mlp-atlas';

async function clickWorld(page, canvas, [x, y, z]) {
  const box = await canvas.boundingBox();
  const yaw = -0.26, pitch = 0.71;
  const horizontal = x * Math.cos(yaw) - z * Math.sin(yaw);
  const depth = x * Math.sin(yaw) + z * Math.cos(yaw);
  const scale = Math.min(box.width / 1060, box.height / 500);
  await page.mouse.click(box.x + box.width * 0.455 + horizontal * scale,
    box.y + box.height * 0.52 - (y * Math.cos(pitch) - depth * Math.sin(pitch)) * scale);
}

async function run() {
  const browser = await chromium.launchPersistentContext(profile, {
    executablePath: chrome,
    headless: true,
    viewport: { width: 1440, height: 900 },
    args: ['--disable-background-networking', '--no-first-run'],
  });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/*', route => new URL(route.request().url()).origin === host ? route.continue() : route.abort());
    page.setDefaultTimeout(10000);
    await page.goto(start);
    const canvas = page.locator('.ow-viewport canvas');
    const layer = page.getByLabel('当前模型层');
    const tools = page.getByRole('group', { name: '分析部件' });
    const element = name => tools.getByRole('button', { name, exact: true });
    const category = name => page.getByRole('group', {name:'MLP 分析类别'}).getByRole('button',{name,exact:true});
    const scene = page.getByRole('region',{name:'模型运行 3D 场景'});
    const consolePanel = page.getByRole('region',{name:'控制台',exact:true});
    const popup = scene.getByRole('region',{name:'对象详情',exact:true});
    const report = popup.getByRole('region', { name: 'Goodfire 神经元分析' });
    const locator = page.getByLabel('输入原生编号');
    const sample = page.locator('.ow-sample-label');
    const query = () => new URL(page.url()).searchParams;
    const checks = [];

    assert.equal(await layer.inputValue(), 'all');
    assert.equal(await locator.count(), 0);
    assert.equal(await popup.count(), 0);
    assert.equal(await page.getByRole('complementary', { name: '对象定位' }).count(), 0);
    assert.equal(await consolePanel.getByRole('tab',{name:'对象详情',exact:true}).count(),0);
    await consolePanel.getByRole('tab',{name:'结构与档案',exact:true}).waitFor();
    await page.screenshot({ path: path.join(result, 'overview.png'), fullPage: true });
    assert.equal(await tools.getByRole('button',{name:/Goodfire/}).count(),0);
    await element('MLP 神经元').click();
    assert.equal(await category('激活').getAttribute('aria-pressed'),'true');
    const results = consolePanel.getByRole('region', {name:'当前观察结果'});
    await results.getByRole('status').getByText('无',{exact:true}).waitFor();
    await category('Goodfire').click();
    await results.getByText('40 层普查档案', { exact: true }).waitFor();
    assert.equal(await layer.inputValue(), 'all');
    await locator.fill('B99/U0');
    await locator.press('Enter');
    await consolePanel.getByRole('status').getByText('使用 B0–B39/U0–U17407。', { exact: true }).waitFor();
    assert.equal(await layer.inputValue(), 'all');
    checks.push('Overview opens without object details; Goodfire is a child category of MLP');

    await canvas.scrollIntoViewIfNeeded();
    await clickWorld(page, canvas, [-90, (1 - 20) * (331.2 / 40) + 20, 43]);
    await page.waitForFunction(() => document.querySelector('[aria-label="当前模型层"]').value === '1');
    const neurons = 17408;
    const columns = Math.ceil(Math.sqrt(neurons * 1.6));
    const rows = Math.ceil(neurons / columns);
    await clickWorld(page, canvas, [-8 + 499 * 0.5 / columns, 20, 31 + 172 * 0.5 / rows]);
    await report.getByRole('heading', { name: 'B0/U0 · Goodfire 风格神经元分析' }).waitFor();
    await popup.getByText('B0/U0', { exact: true }).waitFor();
    assert.equal(await consolePanel.getByRole('region',{name:'Goodfire 神经元分析'}).count(),0);
    await popup.getByRole('button',{name:'参数、特征与证据',exact:true}).click();
    await popup.locator('[aria-label="统一对象详情"]').waitFor();
    await popup.getByRole('button',{name:'参数与响应',exact:true}).waitFor();
    assert.equal(await consolePanel.locator('[aria-label="统一对象详情"]').count(),0);
    await page.screenshot({path:path.join(result,'inspector-b0.png'),fullPage:true});
    await popup.getByRole('button',{name:'返回对象摘要',exact:true}).click();
    await report.getByRole('button', { name: '在 3D 显示此位置' }).first().click();
    await page.waitForFunction(() => Number(document.querySelector('[aria-label="3D 神经元读数"]')?.textContent) === 0.055419921875);
    const original = await sample.innerText();
    assert.match(original, /wikipedia-zh:16652.*token 1006/);
    await page.screenshot({ path: path.join(result, 'goodfire-b0.png'), fullPage: true });
    checks.push('A real layer click and grid click reach the in-scene Goodfire and object inspector; replay recovers the archived BF16 value');
    await category('激活').click();
    assert.equal(await report.count(),0);
    assert.equal(await sample.innerText(),original);
    await results.getByText('17,408 个单元',{exact:true}).waitFor();
    assert.equal(await results.getByLabel('普查着色量').count(),0);
    await category('递归证据').click();
    const recursion = results.getByRole('region',{name:'MLP 递归证据'});
    await recursion.getByRole('status').getByText('无',{exact:true}).waitFor();
    assert.equal(await results.getByText('17,408 个单元',{exact:true}).count(),0);
    await category('Goodfire').click();
    await report.getByRole('heading',{name:'B0/U0 · Goodfire 风格神经元分析'}).waitFor();
    assert.equal(await sample.innerText(),original);
    checks.push('MLP categories show only their own readout and keep the selected corpus sample');

    await element('注意力头').click();
    assert.equal(await layer.inputValue(), '1');
    assert.equal(await sample.innerText(), original);
    await locator.fill('H0');
    await locator.press('Enter');
    await popup.getByText('读哪里 · 当前样本未采集', { exact: true }).waitFor();
    assert.equal(query().get('sblock'), '1');
    assert.equal(query().get('smodule'), 'attn');
    assert.equal(query().get('observeMode'), 'features');
    await page.screenshot({ path: path.join(result, 'same-sample-attention.png'), fullPage: true });
    await element('MLP 神经元').click();
    await popup.getByLabel('3D 神经元读数').getByText('0.055419921875', { exact: true }).waitFor();
    assert.equal(await sample.innerText(), original);
    checks.push('Switching to attention and back preserves the block, source document, token, and MLP selection');

    await element('词嵌入').click();
    assert.equal(await layer.inputValue(), '0');
    assert.equal(await sample.innerText(), original);
    await locator.fill('151936');
    await locator.press('Enter');
    await page.getByRole('status').getByText('请输入 0–151935 的 Token ID。', { exact: true }).waitFor();
    await element('HiddenState').click();
    assert.equal(await layer.inputValue(), '1');
    await locator.fill('D0');
    await locator.press('Enter');
    assert.equal(query().get('smodule'), 'hs');
    await element('输出 · Logit Lens').click();
    assert.equal(await locator.count(), 0);
    assert.equal(await sample.innerText(), original);
    await page.keyboard.press('Escape');
    assert.equal(await popup.count(), 0);
    checks.push('Embedding and HiddenState have contextual locators; output has no duplicated locator');

    await element('MLP 神经元').click();
    await locator.fill('B39/U17407');
    await locator.press('Enter');
    await report.getByRole('heading', { name: 'B39/U17407 · Goodfire 风格神经元分析' }).waitFor();
    await layer.selectOption('all');
    await page.getByRole('button', { name: '上次第 40 层' }).waitFor();
    await page.goto(start);
    assert.equal(await layer.inputValue(), 'all');
    await page.getByRole('button', { name: '上次第 40 层' }).waitFor();
    await element('MLP 神经元').click();
    await category('Goodfire').click();
    await locator.fill('B0/U0');
    await locator.press('Enter');
    await report.getByRole('heading', { name: 'B0/U0 · Goodfire 风格神经元分析' }).waitFor();
    await results.getByText('17,408 个单元',{exact:true}).waitFor();
    const goodfireHelp = results.getByRole('button',{name:'Goodfire 普查说明',exact:true});
    const tooltip = page.getByRole('tooltip');
    assert.equal(await tooltip.count(),0);
    await consolePanel.screenshot({path:path.join(result,'mlp-console.png')});
    await goodfireHelp.hover();
    await tooltip.getByText('在 3D 网格点选神经元，查看自然语料统计和代表性样本。',{exact:true}).waitFor();
    await page.screenshot({path:path.join(result,'mlp-console-help.png')});
    await results.getByText('40 层普查档案',{exact:true}).hover();
    await tooltip.waitFor({state:'hidden'});
    checks.push('Goodfire help is hidden until the heading question mark is hovered');
    await page.getByRole('button', { name: '原生单元', exact: true }).click();
    await page.getByRole('region', { name: '全屏原生单元' }).waitFor();
    assert.equal(await locator.count(), 1);
    await page.getByRole('button', { name: '3D 与控制台' }).click();
    await page.getByRole('button', { name: /退出全屏/ }).click();
    checks.push('Full native view keeps one locator; returning to overview remembers the last transformer layer');
    await page.setViewportSize({width: 810, height: 870});
    assert.ok(await element('MLP 神经元').isVisible());
    assert.ok(await locator.isVisible());
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 810);
    checks.push('The analysis strip and contextual locator stay visible at a narrow workbench width');
    await page.getByRole('button',{name:'⛶ 全屏',exact:true}).click();
    await popup.getByRole('button',{name:'参数、特征与证据',exact:true}).click();
    const canvasBox = await canvas.boundingBox();
    const popupBox = await scene.locator('.aw-pop').boundingBox();
    assert.ok(popupBox.x>=canvasBox.x && popupBox.y>=canvasBox.y);
    assert.ok(popupBox.y+popupBox.height<=canvasBox.y+canvasBox.height+1);
    await page.keyboard.press('Escape');
    assert.equal(await popup.count(),0);
    await scene.getByRole('button',{name:'对象详情',exact:true}).click();
    await popup.waitFor();
    await page.screenshot({path:path.join(result,'fullscreen-inspector.png'),fullPage:true});
    checks.push('Fullscreen details remain inside the canvas and can be closed and reopened without moving the selection');

    const handle = consolePanel.getByRole('button',{name:'移动控制台',exact:true});
    const selectedBefore = [query().get('sblock'),query().get('smodule'),query().get('sindex')];
    const verifyInsideCanvas = async () => {
      const frame = await consolePanel.boundingBox(), area = await canvas.boundingBox();
      assert.ok(frame.x >= area.x && frame.y >= area.y, 'floating controls start within the canvas');
      assert.ok(frame.x + frame.width <= area.x + area.width + 1, 'floating controls stay within canvas width');
      assert.ok(frame.y + frame.height <= area.y + area.height + 1, 'floating controls stay within canvas height');
      return frame;
    };
    const frameBefore = await verifyInsideCanvas();
    const grab = await handle.boundingBox();
    await page.mouse.move(grab.x + 18,grab.y + grab.height/2);
    await page.mouse.down();
    await page.mouse.move(grab.x + 228,grab.y + grab.height/2 - 120,{steps:8});
    await page.mouse.up();
    const dragged = await verifyInsideCanvas();
    assert.ok(dragged.x > frameBefore.x + 100 && dragged.y < frameBefore.y - 80);
    await handle.press('ArrowLeft');
    const movedByKey = await verifyInsideCanvas();
    assert.ok(movedByKey.x < dragged.x);
    await page.screenshot({path:path.join(result,'fullscreen-console.png')});

    const originalCanvas = await canvas.boundingBox();
    await consolePanel.getByRole('button',{name:'关闭控制台',exact:true}).click();
    await consolePanel.waitFor({state:'hidden'});
    const reopen = scene.getByRole('button',{name:'打开控制台',exact:true});
    assert.equal(await reopen.getAttribute('aria-expanded'),'false');
    assert.deepEqual(await canvas.boundingBox(),originalCanvas);
    await reopen.click();
    const reopened = await verifyInsideCanvas();
    assert.equal(reopened.x,movedByKey.x);
    assert.equal(reopened.y,movedByKey.y);
    assert.equal(await category('Goodfire').getAttribute('aria-pressed'),'true');
    assert.deepEqual([query().get('sblock'),query().get('smodule'),query().get('sindex')],selectedBefore);
    await page.setViewportSize({width:420,height:640});
    await page.waitForFunction(() => {
      const frame = document.querySelector('#ow-console').getBoundingClientRect();
      const area = document.querySelector('.ow-viewport canvas').getBoundingClientRect();
      return frame.right <= area.right && frame.bottom <= area.bottom;
    });
    await verifyInsideCanvas();
    await handle.press('Escape');
    await consolePanel.waitFor({state:'hidden'});
    assert.equal(query().get('observeFullscreen'),'1');
    await page.getByRole('button',{name:/退出全屏/}).click();
    await consolePanel.waitFor();
    assert.equal(await handle.count(),0);
    assert.ok((await consolePanel.boundingBox()).y > (await canvas.boundingBox()).y + (await canvas.boundingBox()).height);
    checks.push('Fullscreen console overlays the canvas, moves by mouse and keyboard, stays in bounds, and closes without losing selection');

    const missing = await browser.newPage();
    missing.on('pageerror', error => errors.push(error.message));
    await missing.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.href === endpoint) return route.fulfill({ json: { schema: 'workspace_mlp_atlas.v1', snapshot, runs: [] } });
      return url.origin === host ? route.continue() : route.abort();
    });
    await missing.goto(start + '&sblock=24&smodule=mlp&sindex=7708');
    const unavailable = missing.getByRole('region', { name: 'Goodfire 神经元分析' });
    await unavailable.getByRole('heading', { name: 'B23/U7708 · Goodfire 风格神经元分析' }).waitFor();
    const emptyResults = missing.getByRole('region',{name:'当前观察结果'});
    const missingTooltip = missing.getByRole('tooltip');
    const missingReason = missingTooltip.getByText('当前模型块没有可读取的 MLP 普查。', { exact: true });
    await emptyResults.getByRole('status').getByText('无',{exact:true}).waitFor();
    assert.equal(await missingTooltip.count(),0);
    const missingHelp = emptyResults.getByRole('button',{name:'Goodfire 普查档案缺测原因',exact:true});
    await missing.keyboard.press('Tab');
    await missingHelp.focus();
    await missingReason.waitFor();
    await missing.keyboard.press('Escape');
    await missingTooltip.waitFor({state:'hidden'});
    await missingHelp.hover();
    await missingReason.waitFor();
    checks.push('A confirmed empty Goodfire catalog shows 无 and keeps the reason in keyboard-accessible hover help');

    const failed = await browser.newPage();
    failed.on('pageerror', error => errors.push(error.message));
    let resolveCatalog;
    const catalogResponse = new Promise(resolve => {resolveCatalog = resolve;});
    await failed.route('**/*', async route => {
      const url = new URL(route.request().url());
      if (url.href === endpoint) {
        await catalogResponse;
        return route.fulfill({status:409,json:{detail:'QA 归档清单版本不一致'}});
      }
      return url.origin === host ? route.continue() : route.abort();
    });
    try {
      await failed.goto(start + '&sblock=24&smodule=mlp&sindex=7708');
      const failedResults = failed.getByRole('region',{name:'当前观察结果'});
      await failedResults.getByRole('status').getByText('正在读取 MLP 普查档案…',{exact:true}).waitFor();
      resolveCatalog();
      await failedResults.getByRole('alert').getByText('QA 归档清单版本不一致',{exact:true}).waitFor();
      assert.equal(await failedResults.getByText('无',{exact:true}).count(),0);
    } finally {resolveCatalog();}
    checks.push('A pending or failed Goodfire request has its own state');

    const modes = await browser.newPage();
    modes.on('pageerror', error => errors.push(error.message));
    await modes.route('**/*', route => new URL(route.request().url()).origin === host ? route.continue() : route.abort());
    const modeBar = modes.getByRole('group',{name:'观察模式'});
    const consoleTabs = modes.getByRole('tablist',{name:'控制台功能'});
    const structure = '结构与档案', runTab = '运行与对照', analysis = '分析系统', research = '成果与方法';
    async function expectTabs(names) {
      assert.deepEqual(await consoleTabs.getByRole('tab').allTextContents(),names);
      const selectedTab = consoleTabs.getByRole('tab',{selected:true});
      assert.equal(await selectedTab.count(),1);
      const panel = await selectedTab.getAttribute('aria-controls');
      assert.ok(await modes.locator('#'+panel).isVisible());
    }
    async function mode(name, tabs, screenshot) {
      await modeBar.getByRole('button',{name,exact:true}).click();
      await expectTabs(tabs);
      if (screenshot) await modes.screenshot({path:path.join(result,screenshot),fullPage:true});
    }
    await modes.goto(start+'&observeTab=run&sblock=40&smodule=mlp&sindex=13081');
    await modeBar.getByRole('button',{name:'特征分析',exact:true}).waitFor();
    await expectTabs([structure,analysis]);
    await mode('实时模式',[structure,runTab,analysis],'mode-live.png');
    const livePanel = modes.getByRole('tabpanel',{name:runTab});
    await livePanel.getByRole('region',{name:'运行结果'}).getByRole('status').getByText('无',{exact:true}).waitFor();
    assert.equal(await livePanel.getByRole('heading',{name:'MLP 递归证据'}).count(),0);
    await livePanel.getByRole('button',{name:'本机运行说明',exact:true}).hover();
    await modes.getByRole('tooltip').getByText(/使用本机模型运行输入/).waitFor();
    await livePanel.getByRole('button',{name:'任务模式',exact:true}).click();
    await livePanel.getByRole('button',{name:'探索任务说明',exact:true}).hover();
    await modes.getByRole('tooltip').getByText(/每条最多 1024 输入 token/).waitFor();
    await livePanel.getByRole('button',{name:'自由输入',exact:true}).click();
    await mode('测试记录',[structure,runTab,analysis,research],'mode-archive.png');
    await mode('特征分析',[structure,analysis],'mode-features.png');
    const selected = new URL(modes.url()).searchParams;
    assert.equal(selected.get('sblock'),'40');
    assert.equal(selected.get('sindex'),'13081');
    await modes.getByRole('group',{name:'分析部件'}).getByRole('button',{name:'MLP 神经元',exact:true}).click();
    await modes.getByRole('button',{name:'查相关测试',exact:true}).click();
    await expectTabs([structure,analysis,research]);
    assert.equal(await consoleTabs.getByRole('tab',{selected:true}).innerText(),research);
    await mode('实时模式',[structure,runTab,analysis]);
    await mode('特征分析',[structure,analysis,research]);
    checks.push('Observation modes only render their supported tabs and retain the scene selection; explicit test search enables research in that mode');

    const archived = await browser.newPage();
    archived.on('pageerror', error => errors.push(error.message));
    const data = path.resolve(__dirname,'../../deploy/workspace_data');
    const published = JSON.parse(await fs.readFile(path.join(data,'catalog.json'),'utf8'));
    const docs = new Map();
    for(const id of ['head','b23']){
      docs.set(id,JSON.parse(await fs.readFile(path.join(data,id+'.json'),'utf8')));
    }
    const index = {schema:'workspace_catalog.v1', models:published.models,
      archives:published.archives.filter(archive=>docs.has(archive.id)), resources:published.resources};
    await archived.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.origin !== host) return route.abort();
      if (url.pathname==='/api/research/workspace/catalog') return route.fulfill({json:index});
      if (url.pathname==='/api/research/workspace/resources/selection-cases') {
        return route.fulfill({path:path.join(data,'selection-cases.json'),contentType:'application/json'});
      }
      const archivePath = /\/api\/research\/workspace\/archives\/(head|b23)(?:\/blocks\/(\d+))?$/.exec(url.pathname);
      if (archivePath) {
        const [,id,block] = archivePath, doc = docs.get(id);
        const {snapshot,run,kind,rows} = doc;
        const defaultRow = doc.defaultRow||rows[0].key;
        if(block===undefined)return route.fulfill({json:{schema:'workspace_observation.v1',id,kind,snapshot,run,defaultRow,
          rows:rows.map(({blocks,...site})=>({...site,blocks:Object.fromEntries(Object.entries(blocks)
            .map(([key,field])=>[key,Object.keys(field.fields)]))}))}});
        const row = rows.find(entry=>entry.key===(url.searchParams.get('row')||defaultRow));
        const field = row?.blocks?.[block];
        return field?route.fulfill({json:{schema:'workspace_observation_block.v1',id,kind,snapshot,run,
          row:row.key,block:Number(block),position:row.position,tokenId:row.tokenId,...field}}):
          route.fulfill({status:404,json:{detail:'Fixture block unavailable'}});
      }
      return route.continue();
    });
    await archived.goto(start);
    await archived.getByRole('button',{name:'注意力头',exact:true}).click();
    await archived.getByText('归档对象',{exact:true}).click();
    const shortcuts = archived.getByRole('group',{name:'此部件的归档对象'});
    await shortcuts.getByRole('button',{name:'B26/H36',exact:true}).click();
    await archived.getByRole('region',{name:'B26/H36 归档注意力'}).waitFor();
    assert.equal(new URL(archived.url()).searchParams.get('observeArchive'),'head');
    const address = archived.getByLabel('输入原生编号');
    await address.fill('B23/U7708');
    await address.press('Enter');
    await archived.getByLabel('3D 神经元读数').getByText('0.58984375',{exact:true}).waitFor();
    assert.equal(new URL(archived.url()).searchParams.get('observeArchive'),'b23');
    assert.equal(await archived.getByLabel('3D 归档读出位置').count(),1);
    checks.push('Head shortcut and cross-part B23 address each open their actual archive in one step');

    assert.deepEqual(errors, []);
    const receipt = { passed: true, archiveBlocks: 40, nativeValue: 0.055419921875, sample: original, checks, errors };
    await fs.writeFile(path.join(result,'browser-check.json'), JSON.stringify(receipt,null,2)+'\n');
    console.log(JSON.stringify(receipt));
  } finally {
    await browser.close();
  }
}

run().catch(error => {console.error(error);process.exitCode=1;});
