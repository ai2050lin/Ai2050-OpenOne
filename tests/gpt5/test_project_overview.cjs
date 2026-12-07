'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {checkedDir} = require('../../frontend/electron/storagePolicy');
const {chromium} = require(process.env.PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

const base = process.env.AI2050_PROJECT_QA_URL || 'http://127.0.0.1:5211';
const entry = `${base}/workbench?wb=1&lens=route&rtab=overview`;
const endpoint = `${base}/api/research/project-status`;
const results = checkedDir(process.env.AI2050_PROJECT_QA_OUT || path.join(__dirname, 'result/project_standard'), 64*2**20, '项目总览验收');
const scratch = checkedDir(process.env.AI2050_PROJECT_QA_SCRATCH || path.join(__dirname, '../gpt5_temp/project_standard'), 160*2**20, '浏览器缓存');

async function verify() {
  const profile = fs.mkdtempSync(path.join(scratch, 'playwright-'));
  process.env.TEMP = process.env.TMP = profile;
  const report = {passed:false, checks:[], pageErrors:[]};
  let browser;
  try {
    browser = await chromium.launch({headless:true,
      executablePath:process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe'});
    const page = await browser.newPage({viewport:{width:1440,height:980}, locale:'zh-CN'});
    page.setDefaultTimeout(20000);
    await page.route('**/*', route=>new URL(route.request().url()).origin === base ? route.continue() : route.abort());
    page.on('pageerror', error=>report.pageErrors.push(error.message));
    await page.goto(entry);
    const region = page.getByRole('region', {name:'项目进度与状态'});
    const button = name=>region.getByRole('button', {name, exact:true});
    await region.getByText(/中心在线/).waitFor();
    await region.getByText(/已发布主线/).waitFor();
    await region.getByText(/中心状态读取于/).waitFor();
    assert.equal(await button('研究进展').getAttribute('aria-expanded'),'false');
    assert.equal(await page.getByLabel('研究记录同步').count(),0);
    assert.equal(await page.getByRole('heading', {name:'图谱覆盖与历史'}).count(),0);
    await page.screenshot({path:path.join(results,'overview-desktop.png')});
    report.checks.push('默认显示目标、已发布主线、三个状态入口与真实读取时间');

    await button('研究进展').focus();
    await page.keyboard.press('Enter');
    await region.getByRole('heading',{name:'验证与研究记录'}).waitFor();
    assert.equal(await button('研究进展').getAttribute('aria-expanded'),'true');
    await region.getByRole('link',{name:'复核可回放的逐题反例'}).click();
    await page.getByRole('checkbox',{name:'有反例或已登记限制'}).waitFor();
    assert.equal(await page.getByRole('checkbox',{name:'有反例或已登记限制'}).isChecked(),true);
    const detail = page.getByRole('article',{name:'证据链详情'});
    if(!await detail.isVisible()) await page.locator('.tr-list > button').first().click();
    await detail.getByRole('button',{name:'查看模型输出与反例'}).click();
    await detail.getByText(/最高注意力/).waitFor();
    await detail.getByText(/冻结材料 SHA-256/).waitFor();
    await detail.getByText(/尚未关联科学复核结论/).waitFor();
    const replay = new URL(await detail.getByRole('link',{name:/3D 原值/}).first().getAttribute('href'),base);
    assert.equal(replay.searchParams.get('headCase'),'confirm-000-02');
    await detail.getByRole('link',{name:/3D 原值/}).first().click();
    await page.waitForURL(url=>url.searchParams.get('observeArchive')==='head');
    await page.goto(entry);
    await region.getByText(/中心在线/).waitFor();
    report.checks.push('从总览经真实反例、冻结材料与科学复核状态进入同题 3D 回放');
    await button('任务与节点').click();
    await region.getByRole('heading',{name:'公开模板任务与节点'}).waitFor();
    assert.equal(await button('研究进展').getAttribute('aria-expanded'),'false');
    await region.getByText('关联研究工作单元由管理员视图提供。',{exact:true}).waitFor();
    const waitFixture = async route=>{
      const upstream = await route.fetch();
      const status = await upstream.json();
      status.sources.execution.value = {...status.sources.execution.value,awaiting_audit:3,
        audit_wait:{oldest_known_seconds:3*86400,undated_tasks:1}};
      await route.fulfill({response:upstream,json:status});
    };
    await page.route(endpoint,waitFixture);
    await button('刷新项目状态').click();
    await region.getByText(/待审产物已上传 3 天。1 项缺少可核验的上传时间/).waitFor();
    await page.unroute(endpoint,waitFixture);
    report.checks.push('隔离界面夹具区分已知等待时长和缺失上传时间');
    await button('中心与数据').click();
    await region.getByRole('heading',{name:'服务状态与数据覆盖'}).waitFor();
    await region.getByText('展开各数据源状态',{exact:true}).click();
    await region.getByRole('link',{name:'Goodfire 数据'}).waitFor();
    report.checks.push('键盘和鼠标切换分区、可回查来源，访客仅见公开任务');

    await button('进入当前研发').click();
    await page.waitForURL(url=>url.searchParams.get('station')==='plan');
    await page.goto(entry + '&opane=language');
    await page.getByRole('heading',{name:'图谱覆盖与历史'}).waitFor();
    await page.getByRole('region',{name:'语言图谱详情'}).waitFor();
    await page.getByRole('button',{name:'收起图谱覆盖与历史'}).click();
    await page.getByRole('heading',{name:'图谱覆盖与历史'}).waitFor({state:'hidden'});
    report.checks.push('当前研发直达，旧图谱详情链接可恢复并折叠');

    const disconnect = route=>route.abort();
    await page.route(endpoint, disconnect);
    await button('刷新项目状态').click();
    await region.getByText('缓存记录',{exact:true}).waitFor();
    await region.getByText(/缓存读数/).waitFor();
    await page.unroute(endpoint, disconnect);
    const oldCenter = route=>route.fulfill({status:404,json:{detail:'Not Found'}});
    await page.route(endpoint, oldCenter);
    await button('刷新项目状态').click();
    await region.getByText('当前中心版本尚未提供状态',{exact:true}).waitFor();
    await page.unroute(endpoint, oldCenter);
    await button('刷新项目状态').click();
    await region.getByText(/中心在线/).waitFor();
    report.checks.push('断连缓存、旧中心接口及重新连通三个状态可区分');

    await page.setViewportSize({width:390,height:844});
    await page.waitForFunction(()=>document.documentElement.scrollWidth <= window.innerWidth);
    await page.screenshot({path:path.join(results,'overview-mobile.png')});
    assert.deepEqual(report.pageErrors,[]);
    report.checks.push('390 像素窄屏无水平溢出');
    report.passed = true;
  } finally {
    await browser?.close();
    fs.writeFileSync(path.join(results,'browser-check.json'),JSON.stringify(report,null,2)+'\n');
    const target = fs.realpathSync.native(profile);
    assert.equal(path.dirname(target),fs.realpathSync.native(scratch));
    fs.rmSync(target,{recursive:true,force:true});
  }
  console.log(report.checks.join('\n'));
}

verify().catch(error=>{console.error(error);process.exitCode=1;});
