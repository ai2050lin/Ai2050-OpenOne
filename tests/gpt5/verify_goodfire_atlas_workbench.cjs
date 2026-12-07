'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {checkedDir} = require('../../frontend/electron/storagePolicy');
const {chromium} = require(process.env.PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

const ui = process.env.AI2050_GOODFIRE_UI || 'http://127.0.0.1:15173';
const api = process.env.AI2050_GOODFIRE_API || 'http://127.0.0.1:5001/api/goodfire-atlas';
const out = checkedDir(path.join(__dirname,'result/goodfire_atlas_workbench'),32*2**20,'图谱界面验收');
const scratch = checkedDir(path.join(__dirname,'../gpt5_temp/goodfire_atlas_workbench'),200*2**20,'图谱浏览器缓存');
const local = path.join(__dirname,'../../data/external/goodfire_neuron_atlas/2026-11-09-082204/raw');
const read = rel => JSON.parse(fs.readFileSync(path.join(local,rel),'utf8'));

async function verify() {
  const profile = fs.mkdtempSync(path.join(scratch,'chrome-'));
  const checks = [], errors = [];
  let browser;
  try {
    browser = await chromium.launchPersistentContext(profile,{headless:true,
      executablePath:process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
      viewport:{width:1440,height:980}, locale:'zh-CN',args:['--enable-unsafe-swiftshader'],
      env:{...process.env,TMP:profile,TEMP:profile}});
    const page = await browser.newPage();
    page.setDefaultTimeout(25000);
    page.on('pageerror',e=>errors.push(e.message));
    await page.route('**/*',route=>{
      const url = new URL(route.request().url());
      return !['http:','https:'].includes(url.protocol)||['127.0.0.1','localhost'].includes(url.hostname)
        ? route.continue():route.abort();
    });
    const root='/workbench?wb=1&lens=spatial&view=graph&gview=structure';
    await page.goto(ui+root);
    const models=page.getByRole('combobox',{name:'模型',exact:true});
    const qwen14=models.locator('option').filter({hasText:/14B/i}).first();
    await qwen14.waitFor({state:'attached'});
    const snapshot14=await qwen14.getAttribute('value');
    await models.selectOption(snapshot14);
    const atlas=page.getByRole('region',{name:'模型运行 3D 场景'});
    const scene=atlas.locator('.aw-canvas canvas');
    await scene.waitFor();
    const originalCanvas=await scene.elementHandle();
    await models.selectOption('goodfire-qwen36');
    const keyword=atlas.getByRole('searchbox',{name:'标签关键词'});
    await keyword.waitFor();
    await atlas.getByText('点选模型层展开路由专家。').waitFor();
    assert.equal(await atlas.locator('canvas').count(),1);
    assert.ok(await scene.evaluate((el,old)=>el===old,originalCanvas),'14B and 35B share the mounted canvas');
    assert.match(await scene.getAttribute('aria-label'),/全层概览/);
    const source35=await (await page.request.get(api+'/structure')).json();
    assert.equal(source35.model,'Qwen3.6-35B-A3B');
    assert.equal(source35.labelled.length,40);
    assert.ok(source35.labelled.every(layer=>layer.length===256));
    assert.equal(source35.labelled.flat().reduce((a,b)=>a+b,0),10169256);
    assert.equal(source35.cards.flat().reduce((a,b)=>a+b,0),2930);
    const project=async(x,y,z)=>{
      const b=await scene.boundingBox(),k=Math.min(b.width/1060,b.height/500);
      const yaw=-.26,pitch=.71;
      return {x:b.width*.455+(x*Math.cos(yaw)-z*Math.sin(yaw))*k,
        y:b.height*.52-(y*Math.cos(pitch)-(x*Math.sin(yaw)+z*Math.cos(yaw))*Math.sin(pitch))*k};
    };
    const nativeCell=(i,n,x0,x1,z0,z1)=>project(x0+(x1-x0)*(i%n+.5)/n,20,z0+(z1-z0)*(Math.floor(i/n)+.5)/n);
    const expertCell=i=>nativeCell(i,16,-108,94,-117,117);
    const poleCell=i=>nativeCell(i,32,158,475,-138,157);
    const orangeAt=async pos=>scene.evaluate((c,{x,y})=>{
      const b=c.getBoundingClientRect(),ctx=c.getContext('2d');
      const [r,g,blue]=ctx.getImageData(Math.floor(x*c.width/b.width),Math.floor(y*c.height/b.height),1,1).data;
      return r>160 && r>g*1.35 && g>blue*1.45;
    },pos);
    await keyword.fill('fishing');await atlas.getByRole('button',{name:'搜索',exact:true}).click();
    await atlas.getByText('全部搜索命中',{exact:true}).waitFor();
    const summary=await (await page.request.get(api+'/search?q=fishing&focus=1025')).json();
    assert.equal(summary.total,3903);assert.equal(summary.structure_hits.layers[4],114);
    assert.equal(summary.structure_hits.experts[1],20);assert.ok(summary.structure_hits.poles.includes(355));
    const ly=(5-20)*331.2/40+20;
    // The 35B native block L4 is the fifth plane above the embedding in this shared scene.
    assert.ok(await orangeAt(await project(94,ly,45.5)),'matching model layer is orange in the overview');
    await scene.click({position:await project(10,ly,42)});
    await atlas.locator('.gf3-readout').getByText(/L4 · .*命中 114 个极/).waitFor();
    assert.ok(await orangeAt(await expertCell(1)),'matching expert is orange');
    await scene.click({position:await expertCell(1)});
    await atlas.locator('.gf3-readout').getByText(/E1 · .*命中 20 个极/).waitFor();
    await atlas.getByText('E1 专家档案',{exact:true}).waitFor();
    assert.ok(await orangeAt(await poleCell(355)),'matching native pole is orange');
    const negative=Array.from({length:1024},(_,i)=>i).find(i=>!summary.structure_hits.poles.includes(i));
    assert.ok(!await orangeAt(await poleCell(negative)),'nonmatching pole keeps its coverage colour');
    await scene.click({position:await poleCell(355)});
    const selectedNative=atlas.locator('.gf3-readout').getByText('N177 · 负极 · 有研究卡',{exact:true});
    await selectedNative.waitFor();
    await atlas.getByRole('region',{name:'负极标签'}).locator('summary').click();
    await atlas.getByRole('heading',{name:read('ns11_pages/data/L4_E1_N177__neg.json').explain.headline}).waitFor();
    const ref=await scene.evaluate(el=>el.toDataURL()), bounds=await scene.boundingBox();
    await page.mouse.move(bounds.x+bounds.width*.5,bounds.y+bounds.height*.45);
    await page.mouse.down({button:'right'});await page.mouse.move(bounds.x+bounds.width*.53,bounds.y+bounds.height*.49,{steps:5});await page.mouse.up({button:'right'});
    const changed=image=>page.waitForFunction(img=>document.querySelector('.aw-canvas canvas').toDataURL()!==img,image);
    await changed(ref);const rotated=await scene.evaluate(el=>el.toDataURL());
    await page.mouse.wheel(0,-120);await changed(rotated);
    await atlas.getByRole('button',{name:'复位视角'}).click();
    await scene.click({position:await poleCell(354)});
    await atlas.getByText('当前选择 · 正极').waitFor();
    await scene.click({position:await poleCell(355)});
    await selectedNative.waitFor();
    await atlas.getByRole('button',{name:'收起 E1'}).hover();
    await atlas.locator('.ow-workspace-stage').screenshot({path:path.join(out,'35b-shared-scene.png')});
    await atlas.getByRole('button',{name:'收起 E1'}).click();
    assert.match(await scene.getAttribute('aria-label'),/L4 · 256 个专家$/);
    await atlas.getByRole('combobox',{name:'当前模型层'}).selectOption('all');
    const targetHit=(await (await page.request.get(api+'/search?q=fishing')).json()).items[0].pid;
    await atlas.getByRole('region',{name:'图谱搜索结果'}).locator('li button').first().click();
    await atlas.getByRole('heading',{name:new RegExp('L'+(targetHit>>>18)+'/E'+((targetHit>>>10)&255)+'/N'+((targetHit>>>1)&511))}).waitFor();
    assert.equal(new URL(page.url()).searchParams.get('gfPole'),String(targetHit));
    assert.ok(await scene.evaluate((el,old)=>el===old,originalCanvas));
    await atlas.getByRole('button',{name:'⛶ 全屏'}).click();
    await atlas.getByRole('button',{name:'退出全屏（Esc）'}).waitFor();
    await page.keyboard.press('Escape');
    await atlas.getByRole('button',{name:'⛶ 全屏'}).waitFor();
    for (const [label,value] of [['层','4'],['专家','1'],['神经元','177']])
      await atlas.getByRole('spinbutton',{name:'图谱'+label+'号'}).fill(value);
    await atlas.getByRole('button',{name:'定位',exact:true}).click();
    await atlas.getByRole('region',{name:'负极标签'}).getByRole('button',{name:'图中定位'}).click();
    await selectedNative.waitFor();
    await atlas.locator('.gf3-readout').getByText(/E1 · .*命中 20 个极/).waitFor();
    await atlas.getByRole('combobox',{name:'空间视角'}).selectOption('side');
    await models.selectOption(snapshot14);
    await atlas.getByRole('group',{name:'观察模式'}).waitFor();
    assert.ok(await scene.evaluate((el,old)=>el===old,originalCanvas));
    assert.equal(await atlas.getByRole('combobox',{name:'空间视角'}).inputValue(),'side');
    await atlas.getByRole('combobox',{name:'当前模型层'}).selectOption('5');
    await atlas.getByLabel(/LLM 全部 40 层；当前第 5 层/).waitFor();
    assert.equal(await atlas.getByRole('region',{name:'图谱搜索结果'}).count(),0);
    await models.selectOption('goodfire-qwen36');
    await selectedNative.waitFor();
    await atlas.getByRole('combobox',{name:'空间视角'}).selectOption('iso');
    checks.push('14B 和 35B 来回切换共用同一画布、视角、控制台，层至专家至两极逐级实点');
    checks.push('fishing 的 L4、E1、负极命中和未命中极分别核对画布像素，切换正负极及读取原卡成功');
    checks.push('共用视角的旋转、缩放和复位后原生格命中正确');
    checks.push('收起至层与总览、搜索结果直接展开、编号定位保留高亮、全屏和 Esc 均通过');
    await atlas.getByRole('button',{name:'标签语义地图',exact:true}).click();
    await atlas.getByText(/局部分块 ·/).waitFor();
    assert.equal(new URL(page.url()).searchParams.get('gfPole'),'1049955');
    await atlas.getByRole('button',{name:'3D 模型',exact:true}).click();
    await selectedNative.waitFor();
    await page.reload();await selectedNative.waitFor();
    await atlas.getByRole('button',{name:'标签语义地图',exact:true}).click();
    await atlas.getByText(/局部分块 ·/).waitFor();
    checks.push('两种视图往返及刷新保持所选 35B 原生极');
    const apiSearch = async qs=>(await page.request.get(api+'/search?'+qs)).json();
    const match = await apiSearch('q=fishing');
    assert.ok(match.total>match.map_sample.length && match.map_sample.length>match.items.length);
    assert.ok(match.map_sample.some(([pid])=>(pid>>>18)>30),'map represents later layers');
    const second = await apiSearch('q=fishing&after='+match.next);
    assert.equal(second.total,match.total);
    assert.deepEqual(second.map_sample,match.map_sample);
    assert.ok(second.items.every(r=>r.pid>match.next));
    const scoped=await apiSearch('layer=4&expert=1');
    assert.equal(scoped.total,1024);
    assert.ok(scoped.items.every(r=>(r.pid>>>18)===4 && ((r.pid>>>10)&255)===1));
    assert.equal((await page.request.get(api+'/neurons/40/1/1')).status(),422);
    assert.equal((await page.request.get(api+'/cards/1049954')).status(),404);
    await keyword.fill('fishing');
    await atlas.getByRole('button',{name:'搜索',exact:true}).click();
    const results=atlas.getByRole('region',{name:'图谱搜索结果'});
    const first=results.locator('li button').first();
    await first.waitFor();const firstName=await first.innerText();
    await atlas.getByText('标签命中 · '+match.map_sample.length+' 个代表点',{exact:true}).waitFor();
    assert.match(firstName,/fishing/i);
    await results.getByRole('button',{name:'下一页'}).click();
    await page.waitForFunction(s=>document.querySelector('.gf-results li button')?.innerText!==s &&
      document.querySelector('.gf-results li button'),firstName);
    await first.click(); await atlas.getByText(/局部分块 ·/).waitFor();
    await page.screenshot({path:path.join(out,'label-search.png')});
    checks.push('从模型选择器进入，真实关键词结果分页、在图中定位');
    await keyword.fill('no_match_qzw987654');
    await atlas.getByRole('button',{name:'搜索',exact:true}).click();
    await results.getByText('没有匹配结果。').waitFor();

    const locate=async (l,e,n)=>{
      for(const [label,value] of [['层',l],['专家',e],['神经元',n]]) {
        await atlas.getByRole('spinbutton',{name:'图谱'+label+'号'}).fill(String(value));
      }
      await atlas.getByRole('button',{name:'定位',exact:true}).click();
    };
    await locate(4,1,177);
    const p=atlas.getByRole('region',{name:'正极标签'}), n=atlas.getByRole('region',{name:'负极标签'});
    const raw=read('label_atlas_data/experts/L4_E1.json').neurons.find(row=>row[0]===177);
    await p.getByText(raw[1],{exact:true}).waitFor();
    await n.getByText(raw[3],{exact:true}).waitFor();
    await n.getByRole('button',{name:'图中定位'}).click();
    await n.locator('summary').click();
    const card=read('ns11_pages/data/L4_E1_N177__neg.json');
    await n.getByRole('heading',{name:card.explain.headline}).waitFor();
    assert.equal(await n.locator('.gf-report').textContent(),card.report);
    const source=await page.request.get(await n.getByRole('link',{name:/完整本地卡片/}).getAttribute('href'));
    assert.ok(source.ok());assert.deepEqual(await source.json(),card);
    await page.screenshot({path:path.join(out,'neuron-card.png')});
    assert.equal(new URL(page.url()).searchParams.get('gfPole'),'1049955');
    await page.reload();
    await atlas.getByText('当前选择 · 负极').waitFor();
    await n.getByText(raw[3],{exact:true}).waitFor();
    checks.push('L4/E1/N177 两极与源分片相同，负极卡片正文和完整 JSON 与原档相同，刷新恢复');

    // Choose a known source map coordinate via a genuine canvas hit, independently of its list.
    await atlas.getByRole('button',{name:'全图'}).click();
    await atlas.getByText(/概览抽样 ·/).waitFor();
    const map=await (await page.request.get(api+'/map')).json();
    const [pid,x,y]=map.cards.find(point=>point[1]>20000 && point[1]<45000 && point[2]>15000 && point[2]<42000);
    const canvas=atlas.getByLabel('Goodfire 标签语义地图');
    await canvas.scrollIntoViewIfNeeded();
    const box=await canvas.boundingBox();
    await page.mouse.click(box.x+x/65536*box.width,box.y+(1-y/65536)*box.height);
    await page.waitForFunction(()=>{const value=new URL(location.href).searchParams.get('gfPole');
      return value!==null && Math.abs(Number(value)-1049955)>1;});
    const selected=Number(new URL(page.url()).searchParams.get('gfPole'));
    const entry=await (await page.request.get(api+`/neurons/${selected>>>18}/${(selected>>>10)&255}/${(selected>>>1)&511}`)).json();
    const hit=entry.poles.find(r=>r.pid===selected);
    assert.ok(Math.hypot((hit.xq-x)/65536*box.width,(hit.yq-y)/65536*box.height)<2,'clicked a real point near the intended pixel '+pid);
    await atlas.getByText(hit.label,{exact:true}).first().waitFor();
    checks.push('真实画布点选与原生地址及坐标一致');

    const none=read('label_atlas_data/experts/L0_E0.json').neurons.find(r=>!r[1]&&!r[3]);
    await locate(0,0,none[0]);
    await p.getByText('此极没有公开标签或地图坐标。').waitFor();
    await n.getByText('此极没有公开深度研究卡').waitFor();
    await locate(39,255,511);
    await atlas.getByRole('heading',{name:/L39\/E255\/N511/}).waitFor();
    await locate(4,1,'');
    await results.getByRole('heading',{name:'编号浏览'}).waitFor();
    await results.locator('li').first().waitFor();
    await page.setViewportSize({width:390,height:844});
    assert.ok(await atlas.evaluate(el=>el.scrollWidth<=el.clientWidth+2),'atlas fits phone width');
    await atlas.getByRole('button',{name:'3D 模型',exact:true}).click();
    await locate(0,0,'');
    await atlas.getByText('E0 · 464 个有标签的极 · 0 张研究卡',{exact:true}).waitFor();
    await page.reload();
    await atlas.getByText('E0 · 464 个有标签的极 · 0 张研究卡',{exact:true}).waitFor();
    assert.ok(await atlas.evaluate(el=>el.scrollWidth<=el.clientWidth+2),'shared native scene fits phone width');
    checks.push('空标签、无卡、编号边界、按专家浏览、移动布局');
    await models.selectOption(snapshot14);
    await page.getByRole('group',{name:'观察模式'}).waitFor();
    await page.route('**/api/goodfire-atlas/status',route=>route.fulfill({json:{
      schema:'goodfire_public_atlas.v1',available:false}}));
    await page.getByRole('combobox',{name:'模型',exact:true}).selectOption('goodfire-qwen36');
    await atlas.getByText(/本机缺少图谱数据/).waitFor();
    await page.unroute('**/api/goodfire-atlas/status');
    await atlas.getByRole('button',{name:'重新连接'}).click();
    await keyword.waitFor();
    checks.push('返回原工作台，缺包提示及重新连接恢复');
    assert.deepEqual(errors,[]);
    const report={checkedAt:new Date().toISOString(),passed:true,checks,pageErrors:errors,
      denseSnapshot:snapshot14,atlasRelease:source35.release,query:'fishing',matchingPoles:summary.total,
      example:{layer:4,expert:1,neuron:177,polarity:'negative',layerHits:114,expertHits:20},
      screenshot:'35b-shared-scene.png'};
    fs.writeFileSync(path.join(out,'shared-scene-browser.json'),JSON.stringify(report,null,2));
    console.log(JSON.stringify({passed:true,checks},null,2));
  } finally {
    if(browser)await browser.close();
    if(path.dirname(profile)===scratch && path.basename(profile).startsWith('chrome-'))fs.rmSync(profile,{recursive:true,force:true});
  }
}
verify().catch(err=>{console.error(err);process.exitCode=1;});
