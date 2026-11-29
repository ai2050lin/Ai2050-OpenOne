const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

const [origin, out] = process.argv.slice(2);
const root = origin + '/api/research/workspace/private/archives/phase3115-residual-bypass';
const exact = (field, measure, i) => Buffer.from(field.fields[measure], 'base64').readFloatLE(4*i);

async function main() {
  const browser = await chromium.launchPersistentContext(path.join(out, 'browser-profile'), {
    executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true, viewport: { width: 1440, height: 1000 },
    args: ['--disable-background-networking','--disable-component-update','--disable-crash-reporter'],
  });
  const page = await browser.newPage();
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  async function get(url) {
    const response = await page.request.get(url);
    assert.ok(response.ok(), 'unavailable slice: '+url);
    return response.json();
  }
  try {
    await page.route('**/*', route=>new URL(route.request().url()).origin===origin?route.continue():route.abort());
    await page.goto(origin);
    const manifest = await get(root);
    const controls = page.getByRole('group',{name:'实测研究回放'});
    await controls.getByText(/整体预测/).waitFor();
    const liveCase = controls.getByLabel('实测原题');
    assert.equal(await liveCase.inputValue(), manifest.caseId);
    assert.equal(await liveCase.locator('option').count(),manifest.study.cases.length);
    await page.locator('.ow-viewport canvas').waitFor();
    const mid = manifest.study.mid;
    await controls.getByRole('button',{name:'B32 入块残差差',exact:true}).click();
    const b32 = await get(root+'/blocks/32?row=route_delta');
    const measured = exact(b32,'residual_intervention',mid.index);
    await page.getByRole('region',{name:'对象详情'}).getByText('B32 入块残差差 '+measured,{exact:true}).waitFor();
    await page.screenshot({path:path.join(out,'b32-residual-3d.png')});

    await controls.getByRole('button',{name:'B36 八单元',exact:true}).click();
    const variants = controls.getByLabel('实测实验条件');
    const activation = await get(root+'/blocks/36?row=route_delta');
    const slot = activation.mlpIndices.indexOf(manifest.study.receiver.index);
    const actual = exact(activation,'mlp_activation',slot);
    assert.equal(actual, manifest.study.counter.actual[slot]);
    const waitValue = value=>page.waitForFunction(v =>
      document.querySelector('[aria-label="3D 神经元读数"]')?.textContent===String(v),value);
    await waitValue(actual);
    await variants.selectOption('mid');
    const prediction = await get(root+'/blocks/36?row=mid');
    const modeled = exact(prediction,'mlp_activation',slot);
    await waitValue(modeled);
    await page.getByRole('region',{name:'对象详情'}).getByText(/A 激活预测值/).waitFor();
    await controls.getByText('结果与缺测',{exact:true}).click();
    await controls.getByText(/B32 接续预测 · B36 MSE/).waitFor();
    await page.screenshot({path:path.join(out,'residual-prediction-3d.png')});

    const other = 'crb-heldout_frame-query_swap-017-0';
    await liveCase.selectOption(other);
    await page.waitForFunction(id=>document.querySelector('[aria-label="实测原题"]')?.value===id,other);
    await variants.selectOption('route');
    await controls.getByText('改读首词 红 · 原生首词 蓝',{exact:true}).waitFor();
    const unseen = await page.request.get(root+'?case=unobserved-case');
    assert.equal(unseen.status(),404);
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(out,'browser-check.json'),JSON.stringify({
      case:manifest.caseId, cases:manifest.study.cases.length, midBlock:32, midIndex:mid.index, midValue:measured,
      position:b32.position, tokenId:b32.tokenId, receiverUnit:manifest.study.receiver.index, actualDeltaA:actual,
      midPredictionAbsolute:modeled, other, errors,
    },null,2));
  } catch (error) {
    await page.screenshot({path:path.join(out,'browser-debug.png')}).catch(()=>{});
    throw error;
  } finally {
    await browser.close();
  }
}

main().catch(error=>{console.error(error);process.exitCode=1;});
