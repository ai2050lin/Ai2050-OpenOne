'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {_electron} = require(process.env.PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
const {checkedDir} = require('../../frontend/electron/storagePolicy');
const snapshot = require('../../deploy/workspace_data/catalog.json').models.find(m=>m.model==='Qwen3-14B').model_snapshot;
const source = 'http://127.0.0.1:5098';
const result = checkedDir(path.join(__dirname,'result/model_locator_1_0_27'),32*2**20,'模型定位验收');
const temp = checkedDir(path.join(__dirname,'../glm5_temp/model_locator_1_0_27'),256*2**20,'客户端验收缓存');
const baseline = process.argv.includes('--baseline');
const packaged = path.join(baseline?path.join(__dirname,'result/qwen14_full_mlp_3d'):result,'desktop/win-unpacked');
const exe = fs.readdirSync(packaged).find(file=>file.startsWith('AI2050')&&file.endsWith('.exe'));
const receipt = {passed:false, checks:[], errors:[], writes:[]};

async function verify() {
  const profile = fs.mkdtempSync(path.join(temp,'qa-'));
  let app;
  try {
    app=await _electron.launch({executablePath:path.join(packaged,exe),args:['--user-data-dir='+path.join(profile,'profile')],
      env:{...process.env,AI2050_CLIENT_SERVER:source,AI2050_NODE_HOME:path.join(profile,'node'),
        AI2050_STORAGE_ROOT:profile,TEMP:profile,TMP:profile}});
    receipt.version=await app.evaluate(({app})=>app.getVersion());
    assert.equal(receipt.version,baseline?'1.0.26':'1.0.27');
    const page=await app.firstWindow();
    await page.waitForURL(/^file:/);
    await page.route('**/*',route=>{
      const url=new URL(route.request().url());
      if (!url.protocol.startsWith('http')) return route.continue();
      if(url.origin===source&&route.request().method()==='GET') return route.continue();
      if(route.request().method()!=='GET')receipt.writes.push(url.pathname);
      return route.abort();
    });
    page.on('pageerror',e=>receipt.errors.push(e.message));
    page.setDefaultTimeout(15000);
    await page.goto(page.url().split('?')[0]+'?wb=1&lens=spatial&view=graph&gview=structure&observeMode=features&observeTab=object&snapshot='+snapshot);
    const scene=page.getByRole('region',{name:'模型运行 3D 场景'}), dock=page.getByRole('region',{name:'控制台',exact:true});
    const modes=scene.getByRole('group',{name:'观察模式'}), shortcuts=scene.getByRole('group',{name:'有归档的对象'});
    const button=(parent,name)=>parent.getByRole('button',{name,exact:true});
    const mode=async name=>assert.equal(await button(modes,name).getAttribute('aria-pressed'),'true');
    const query=()=>new URL(page.url()).searchParams;
    const addr=scene.getByLabel('输入原生编号');
    const find=async value=>{await addr.fill(value);await addr.press('Enter');};
    const results=dock.getByRole('region',{name:'当前观察结果'});
    const raw=value=>page.waitForFunction(v=>document.querySelector('.ow-results [aria-label="普查神经元原值"]')?.textContent===v,value);
    await button(shortcuts,'B23/U7708').click();
    if(baseline) {
      await mode('测试记录');
      receipt.checks.push('复现旧版从特征分析点归档对象后自动进入测试记录');
    } else {
      await mode('特征分析');
      assert.equal(query().get('observeArchive'),null); assert.equal(query().get('run'),null);
      assert.equal(await dock.locator('[aria-label="研究记录同步"]').count(),await page.locator('[aria-label="研究记录同步"]').count());
      await dock.getByText('研究记录与来源',{exact:true}).click();
      await dock.locator('[aria-label="研究记录同步"]').waitFor();
      await dock.getByText('研究记录与来源',{exact:true}).click();
      await raw('0.13476703412881927');
      const card=dock.getByRole('region',{name:'Goodfire 神经元分析'});
      await card.getByText(/留出集命中/).waitFor();
      await button(card,'在 3D 显示此位置').first().click();
      await raw('0.58984375');
      assert.equal(await scene.locator('output').count(),0);
      receipt.checks.push('B23/U7708 快捷定位和高响应语料回放保留特征模式，下方面板逐值匹配普查');
      await button(shortcuts,'B26/H36').click();
      await mode('特征分析');assert.equal(await card.count(),0);
      await dock.getByRole('tab',{name:'插件分析'}).click();
      await find('B26/H3/D7');await mode('特征分析');
      assert.equal(query().get('observeFullscreen'),null);
      await results.getByText('B26/H3/D7',{exact:true}).waitFor();
      assert.equal(await dock.getByRole('tab',{name:'插件分析'}).getAttribute('aria-selected'),'true');
      await find('B999/U0');await scene.getByRole('status').filter({hasText:/使用 B0/}).waitFor();
      assert.equal(query().get('sindex'),'3');
      await button(scene,'精确定位').click();
      const form=scene.getByRole('form',{name:'原生索引定位'});
      await form.locator('[name=layer]').fill('24');await form.locator('[name=index]').fill('7708');
      await button(form,'定位单元').click();await mode('特征分析');
      assert.equal(query().get('sindex'),'7708');
      const canvas=scene.locator('.aw-canvas canvas');
      await canvas.scrollIntoViewIfNeeded();
      const b=await canvas.boundingBox(), k=Math.min(b.width/1060,b.height/500);
      const x=-8+151*(3.5/8), z=-147+113*(0.5/5), yaw=-.26, pitch=.71;
      await canvas.click({position:{x:b.width*.455+(x*Math.cos(yaw)-z*Math.sin(yaw))*k,
        y:b.height*.52-(20*Math.cos(pitch)-(x*Math.sin(yaw)+z*Math.cos(yaw))*Math.sin(pitch))*k}});
      await results.getByText('B23/H3',{exact:true}).waitFor();
      await mode('特征分析');
      assert.equal(await dock.getByRole('tab',{name:'插件分析'}).getAttribute('aria-selected'),'true');
      receipt.checks.push('手输、越界、精确定位及真实 3D 网格点击保留工具、模式与窗口');
      await button(modes,'实时模式').click();
      const draft=dock.getByLabel('运行文本');
      await draft.fill('保留这段未运行的文本。');
      await button(shortcuts,'B26/H36').click();await mode('实时模式');
      assert.equal(await draft.inputValue(),'保留这段未运行的文本。');assert.equal(query().get('run'),null);
      await button(scene,'查相关测试').click();
      await mode('实时模式');assert.equal(await dock.getByRole('tab',{name:'成果与方法'}).getAttribute('aria-selected'),'true');
      await button(results,'回放测试记录').first().click();await mode('测试记录');
      const run=query().get('run'), archive=query().get('observeArchive');assert.ok(run&&archive);
      await dock.getByRole('region',{name:'B26/H36 归档注意力'}).waitFor();
      await dock.getByRole('region',{name:'归档测试读数'}).getByText(/实际输出/).waitFor();
      assert.equal(await scene.getByText(/实际输出/).count(),0);
      const plugins=dock.getByRole('group',{name:'分析插件'});
      await button(plugins,'管理插件').click();
      await dock.getByRole('group',{name:'插件管理'}).getByLabel('注意力分布',{exact:true}).check();
      await button(plugins,'注意力分布').click();
      await button(dock,'将注意力结果标在 3D').click();
      const pinned=results.getByRole('region',{name:'已标记的分析结果'});
      await pinned.getByText(/熵/).waitFor();
      assert.equal(await scene.locator('canvas[data-archive-count="2"]').count(),1);
      await button(shortcuts,'B23/U7708').click();
      assert.equal(query().get('run'),run);assert.equal(query().get('observeArchive'),archive);
      await pinned.waitFor({state:'hidden'});
      assert.equal(await results.getByRole('region',{name:'归档测试读数'}).count(),0);
      receipt.checks.push('Head 插件标记在 3D，分析数值在下方面板，换对象后旧读数消失');
      await button(modes,'实时模式').click();await dock.getByRole('tab',{name:'运行与对照'}).click();
      assert.equal(await draft.inputValue(),'保留这段未运行的文本。');
      receipt.checks.push('实时定位保留输入，查询在下方面板打开，主动回放后定位仍保留原归档');
      await button(modes,'特征分析').click();await dock.getByRole('tab',{name:'对象详情'}).click();
      await find('B39/U17407');await card.getByText(/留出集命中/).waitFor();
      await button(scene,'原生单元').click();await mode('特征分析');
      const full=scene.getByRole('region',{name:'全屏原生单元'});
      const heat=full.locator('[data-field-canvas]');
      await heat.waitFor();await results.locator('[data-field-value]').waitFor();
      assert.ok(!(await full.locator('[data-field-value]').count()));
      await heat.focus();await heat.press('ArrowLeft');
      await results.getByText('U17406',{exact:true}).waitFor();
      await card.getByRole('heading',{name:/B39\/U17406/}).waitFor();
      const top=await scene.boundingBox(),bottom=await dock.boundingBox();
      assert.ok(top.y+top.height<=bottom.y+1);
      await button(dock,'收起面板').click();await button(dock,'展开面板').click();
      await page.screenshot({path:path.join(result,'fullscreen-results.png')});
      await button(scene,'3D 与控制台').click();await button(scene,'退出全屏（Esc）').click();
      await mode('特征分析');assert.equal(query().get('sindex'),'17406');
      await button(shortcuts,'B23/U7708').click();await card.getByText(/留出集命中/).waitFor();
      await page.screenshot({path:path.join(result,'object-results.png')});
      receipt.checks.push('全屏热力图键盘换单元、底部读数、档案、面板收放及返回 3D 同步');
    }
    assert.deepEqual(receipt.errors,[]);assert.deepEqual(receipt.writes,[]);
    receipt.passed=true;
  } finally {
    await app?.close();
    fs.writeFileSync(path.join(result,baseline?'before.json':'desktop-check.json'),JSON.stringify(receipt,null,2));
    const actual=fs.realpathSync.native(profile);
    assert.equal(path.dirname(actual),fs.realpathSync.native(temp));
    fs.rmSync(actual,{recursive:true,force:true});
  }
}
verify().then(()=>console.log(receipt.checks)).catch(error=>{console.error(error);process.exitCode=1;});
