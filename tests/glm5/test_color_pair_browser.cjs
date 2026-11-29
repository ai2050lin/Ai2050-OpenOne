const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require(process.env.AI2050_PLAYWRIGHT_CORE ||
  'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');

const [origin, input, output] = process.argv.slice(2);
const dist = path.resolve(__dirname,'../../frontend/dist');
const account = {role:'admin', username:'sandbox', display_name:'sandbox', user_id:'sandbox-user'};
const value = (encoded,index,dtype) => {
  const buffer=Buffer.from(encoded,'base64');
  if(dtype==='float32')return buffer.readFloatLE(index*4);
  const bits = buffer.readUInt16LE(index*2);
  const float = Buffer.alloc(4);
  float.writeUInt32LE((bits<<16)>>>0);
  return float.readFloatLE();
};

async function run() {
  const fixture = JSON.parse(await fs.readFile(input,'utf8'));
  const [a,b] = fixture.archives;
  const query = new URLSearchParams({wb:'1',lens:'spatial',view:'graph',gview:'structure',snapshot:a.snapshot,
    observeMode:'archive',observeArchive:a.id,sblock:a.location.layer,smodule:a.location.module,
    sindex:a.location.index,observeOverview:'0'});
  const browser=await chromium.launchPersistentContext(path.join(output,'profile'),{
    executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,
    viewport:{width:1440,height:1000},
    args:['--disable-background-networking','--disable-component-update','--disable-crash-reporter'],
  });
  const page = await browser.newPage();
  const errors = [];
  try {
    page.on('pageerror',error=>errors.push(error.message));
    page.setDefaultTimeout(12000);
    await page.addInitScript(({origin,account})=>{
      localStorage.setItem('ai2050-session:'+origin,'browser-fixture');
      localStorage.setItem('ai2050-user:'+origin,JSON.stringify(account));
    },{origin,account});
    await page.route('**/*',async route=>{
      const url = new URL(route.request().url());
      if (url.origin!==origin) return route.abort();
      const prefix='/api/research/workspace/';
      if (url.pathname==='/api/auth/status') return route.fulfill({json:{user:account,logged_in:true}});
      if (url.pathname===prefix+'catalog') return route.fulfill({json:{schema:'workspace_catalog.v1',models:[fixture.model],archives:[],resources:[]}});
      if (url.pathname===prefix+'private/catalog') return route.fulfill({json:{schema:'workspace_private_catalog.v1',archives:fixture.archives}});
      if (url.pathname==='/api/test-archive/runs') return route.fulfill({json:{total:1,items:[fixture.run]}});
      if (url.pathname==='/api/test-archive/objects/'+fixture.run.receipt.artifacts[0].sha256)
        return route.fulfill({contentType:'application/jsonl; charset=utf-8',body:fixture.cases});
      if (url.pathname.startsWith(prefix+'private/archives/')) {
        const [id, operation, block] = url.pathname.slice((prefix+'private/archives/').length).split('/');
        const json = operation ? fixture.blocks[id]?.[block+':'+url.searchParams.get('row')] : fixture.manifests[id];
        return json?route.fulfill({json}):route.fulfill({status:404,json:{detail:'未采集'}});
      }
      if (url.pathname.startsWith('/api/')) return route.fulfill({status:404,json:{detail:'未随验证公开'}});
      const filename = path.resolve(dist,url.pathname==='/'?'index.html':'.'+url.pathname);
      if (!filename.startsWith(dist+path.sep)) return route.abort();
      try {
        return await route.fulfill({path:filename});
      } catch {
        return route.fulfill({status:404,body:''});
      }
    });
    await page.goto(origin+'/?'+query);
    const group = page.getByRole('group',{name:'颜色绑定原题对照'});
    await group.getByText(a.caseId,{exact:false}).waitFor();
    await page.locator('.ow-viewport canvas').waitFor();
    if(fixture.causal){
      await page.getByLabel('颜色图谱着色口径').selectOption('intervention');
      if(await page.getByRole('button',{name:'对象详情',exact:true}).count()){
        await page.getByRole('button',{name:'对象详情',exact:true}).click();
      }
      await page.getByRole('button',{name:'参数、特征与证据',exact:true}).click();
      const expected=value(fixture.blocks[a.id]['36:query'].fields.mlp_intervention,a.location.index,'float32');
      await page.waitForFunction(n=>document.querySelector('[aria-label="MLP 干预差值"]')?.textContent===n,String(expected));
      await page.getByText('证据与缺测',{exact:true}).click();
      await page.getByText(/正确色分差损失 · 联合/).waitFor();
      assert.deepEqual(errors,[]);
      await page.screenshot({path:path.join(output,'color-intervention.png')});
      await fs.writeFile(path.join(output,'browser-intervention-check.json'),JSON.stringify({
        caseId:a.caseId, unit:a.location.index, nativeDelta:expected, errors
      },null,2));
      return;
    }
    const pos=page.getByLabel('3D 归档读出位置');
    assert.equal(await pos.inputValue(),'query');
    const scale=page.getByRole('button',{name:'锁定色标'});
    await page.getByLabel('Head 着色量').selectOption('strength');
    await scale.click();
    assert.equal(await scale.getAttribute('aria-pressed'),'true');
    await group.getByRole('button',{name:'当前题减对照题'}).click();
    await group.getByRole('button',{name:'切到对照原题'}).click();
    await group.getByText(b.caseId,{exact:false}).waitFor();
    assert.equal(await scale.getAttribute('aria-pressed'),'true');
    await pos.selectOption('source-0');
    assert.equal(await pos.inputValue(),'source-0');
    await pos.selectOption('query');
    if (await page.getByRole('button',{name:'对象详情',exact:true}).count()) {
      await page.getByRole('button',{name:'对象详情',exact:true}).click();
    }
    await page.getByRole('button',{name:'参数、特征与证据',exact:true}).click();
    const channel = page.getByLabel('3D Head 通道');
    assert.equal(await channel.locator('option').count(),128);
    const raw = page.getByLabel('Head 通道原值');
    const zBlock = fixture.blocks[b.id]['29:query'];
    const field = zBlock.fields;
    const expected = value(field.head_z,10*128,zBlock.dtypes?.head_z);
    await page.waitForFunction(n=>document.querySelector('[aria-label="Head 通道原值"]')?.textContent===n,String(expected));
    const comparison = value(fixture.blocks[a.id]['29:query'].fields.head_z,10*128,zBlock.dtypes?.head_z);
    await page.getByText('对照 Z '+comparison+' · 差值 '+(expected-comparison),{exact:true}).waitFor();
    let attribution;
    if(fixture.gradient){
      const measure=page.getByLabel('颜色图谱着色口径');
      await measure.selectOption('attribution');
      attribution=value(field.head_attribution,10*128,'float32');
      await page.waitForFunction(n=>document.querySelector('[aria-label="Head 通道归因"]')?.textContent===n,String(attribution));
      await page.screenshot({path:path.join(output,'color-attribution.png')});
      await measure.selectOption('raw');
    }else await page.screenshot({path:path.join(output,'color-pair.png')});
    const mlp=page.getByRole('button',{name:'原生单元',exact:true});
    await mlp.click();
    await page.getByLabel('原生对象类型',{exact:true}).selectOption('ffn');
    if(fixture.gradient)await page.getByLabel('原生单元模型块',{exact:true}).selectOption('36');
    const ffn=page.getByRole('region',{name:'全屏原生单元'});
    await ffn.getByText(/17408|17,408/).first().waitFor();
    const mlpBlock=fixture.blocks[b.id][(fixture.gradient?'36':'29')+':query'];
    const mlpExpected = value(mlpBlock.fields.mlp_activation,0,mlpBlock.dtypes?.mlp_activation);
    await page.waitForFunction(n=>document.querySelector('[data-field-value]')?.textContent===n,String(mlpExpected));
    await page.getByRole('tab',{name:'成果与方法',exact:true}).click();
    await page.getByRole('tab',{name:'测试记录',exact:true}).click();
    await page.getByLabel('记录来源').selectOption('center');
    await page.getByRole('button',{name:new RegExp(fixture.run.plan.title.replace(/[-/]/g,'\\$&'))}).click();
    await page.getByText('逐题结果与下载',{exact:true}).click();
    await page.getByRole('button',{name:'读取逐题结果',exact:true}).click();
    await page.getByText(a.caseId,{exact:true}).click();
    await page.getByRole('button',{name:'在 3D 中回放本题',exact:true}).click();
    await group.getByText(a.caseId,{exact:false}).waitFor();
    assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(output,fixture.gradient?'browser-gradient-check.json':'browser-check.json'),JSON.stringify({
      realLocalCases:[a.caseId,b.caseId], scene:true, pairSwitch:true, delta:true, lockedScale:true,
      sourcePosition:true, headChannels:128, headZ0:expected, headDiff:expected-comparison, ffnWidth:17408,
      ffnUnit0:mlpExpected, attribution, recordsSameCase:true, errors,
    },null,2));
  } catch (error) {
    const body = await page.locator('body').innerText({timeout:1000}).catch(()=> '');
    await fs.writeFile(path.join(output,'browser-debug.json'),JSON.stringify({url:page.url(),body:body.slice(0,5000),errors}));
    await page.screenshot({path:path.join(output,'browser-debug.png')}).catch(()=>{});
    throw error;
  } finally {
    await browser.close();
  }
}
run().catch(error=>{console.error(error);process.exitCode=1;});
