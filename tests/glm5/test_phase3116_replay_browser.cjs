const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

const [origin,out]=process.argv.slice(2);
const endpoint=origin+'/api/research/workspace/private/archives/phase3116-late-mlp';
const number=(field,quantity,i)=>Buffer.from(field.fields[quantity],'base64').readFloatLE(i*4);

async function main() {
  const browser=await chromium.launchPersistentContext(path.join(out,'browser-profile'),{
    executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,
    viewport:{width:1440,height:1000},
    args:['--disable-background-networking','--disable-component-update','--disable-crash-reporter'],
  });
  const page=await browser.newPage();
  page.setDefaultTimeout(15000);
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  async function get(url) {
    const response=await page.request.get(url);
    assert.ok(response.ok(),url);
    return response.json();
  }
  try {
    await page.route('**/*',route=>new URL(route.request().url()).origin===origin?route.continue():route.abort());
    await page.goto(origin);
    const sample=await get(endpoint);
    const viewer=page.getByRole('group',{name:'晚层 MLP 实测回放'});
    const select=viewer.getByLabel('实测原题');
    await viewer.getByText(/原生首词 蓝 · 改读首词 红/).waitFor();
    await page.locator('.ow-viewport canvas').waitFor();
    assert.equal(await select.inputValue(),sample.caseId);
    await viewer.getByText('归因、恢复与反例',{exact:true}).click();
    await viewer.getByText('本题输出分差及等幅对照',{exact:true}).click();
    const known=viewer.getByRole('row').filter({hasText:'B39 整块 MLP 恢复'});
    await known.waitFor();
    const cells=known.getByRole('cell');
    assert.equal(await cells.nth(1).textContent(),'2');
    assert.equal(await cells.nth(2).textContent(),'-2.5');
    await known.scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(out,'blue-red-diagnostic-3d.png')});

    const fresh=sample.study.cases.find(id=>id.startsWith('clm-new_frame'))||
      sample.study.cases.find(id=>id.startsWith('clm-confirm'));
    assert.ok(fresh);
    await select.selectOption(fresh);
    await page.waitForFunction(id=>document.querySelector('[aria-label="实测原题"]')?.value===id,fresh);
    const manifest=await get(endpoint+'?case='+encodeURIComponent(fresh));
    const receiver=manifest.study.receiver;
    await viewer.getByRole('button',{name:'B'+(receiver.layer-1)+' 原生单元',exact:true}).click();
    const block=await get(endpoint+'/blocks/'+(receiver.layer-1)+'?row=route_delta&case='+encodeURIComponent(fresh));
    const slot=block.mlpIndices.indexOf(receiver.index);
    const activation=number(block,'mlp_activation',slot);
    const gate=number(block,'mlp_gate',slot);
    for(const [measure,value] of [['mlp_activation',activation],['mlp_gate',gate]]){
      await viewer.getByLabel('实测 MLP 数值').selectOption(measure);
      await page.waitForFunction(v=>document.querySelector('[aria-label="3D 神经元读数"]')?.textContent===String(v),value);
    }
    await page.screenshot({path:path.join(out,'late-mlp-native-3d.png')});
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(out,'browser-check.json'),JSON.stringify({
      flip:sample.caseId, measuredCases:sample.study.cases.length, fresh, block:receiver.layer-1,
      unit:receiver.index, deltaA:activation,deltaG:gate,tokenId:block.tokenId,position:block.position,errors,
    },null,2));
  } catch(error) {
    await fs.writeFile(path.join(out,'browser-debug.json'),JSON.stringify({url:page.url(),errors,
      message:error.message,body:(await page.locator('body').innerText().catch(()=>'' )).slice(0,3000)},null,2));
    await page.screenshot({path:path.join(out,'browser-debug.png')}).catch(()=>{});
    throw error;
  } finally {
    await browser.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
