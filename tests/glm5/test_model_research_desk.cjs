'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require(process.env.PLAYWRIGHT_CORE||'C:/Users/Admin/.workbuddy/binaries/node/workspace/node_modules/playwright-core');
const {checkedDir}=require('../../frontend/electron/storagePolicy');
const out=checkedDir(path.join(__dirname,'result/model_research_space'),24*2**20);
const scratch=checkedDir(path.join(__dirname,'../glm5_temp'),160*2**20);
const temp=fs.mkdtempSync(path.join(scratch,'research-desk-'));
const report={passed:false,checks:[],errors:[],external:[]};
const entry=path.resolve(__dirname,'../../research/glm5/docs/previews/model-research-desk/index.html');
const standalone=path.join(path.dirname(entry),'模型分析.html');
const file=pathToFileURL(standalone).href;
function makeOfflinePage(){
  const read=f=>fs.readFileSync(path.resolve(path.dirname(entry),f),'utf8');
  const scripts=[];
  const html=fs.readFileSync(entry,'utf8')
    .replace('<link rel="stylesheet" href="desk.css">',()=>'<style>'+read('desk.css')+'</style>')
    .replace(/<script defer src="([^"]+)"><\/script>/g,(_,f)=>{
      scripts.push('<script>'+read(f).replace(/<\/script/gi,'<\\/script')+'</script>');return '';
    })
    .replace('</body>',()=>scripts.join('\n')+'</body>');
  fs.writeFileSync(standalone,html);
}
async function verify(){
  process.env.TMP=process.env.TEMP=process.env.TMPDIR=temp;
  let browser;
  try{
    makeOfflinePage();
    browser=await chromium.launch({executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
    const page=await browser.newPage({viewport:{width:1360,height:900},locale:'zh-CN'});
    page.on('pageerror',e=>report.errors.push(e.message));page.on('requestfailed',r=>report.errors.push(r.url()));
    await page.route(/^https?:/,r=>{report.external.push(r.request().url());return r.abort();});
    const click=sel=>page.locator(sel+':visible').click(),read=sel=>page.locator(sel).innerText(),match=async(sel,re)=>assert.match(await read(sel),re);
    page.setDefaultTimeout(5000);await page.goto(file);
    await match('.input-preview pre',/^x = 22\s+x -= 2\s+x \+= 7$/);
    const frame=()=>page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
    const image=async()=>{await frame();return page.locator('#scene').evaluate(c=>c.toDataURL());};
    await page.evaluate(()=>{window.reviewScene=document.querySelector('#scene');});
    const sameScene=async()=>{assert.ok(await page.locator('#scene').isVisible());assert.ok(await page.evaluate(()=>window.reviewScene===document.querySelector('#scene')));};
    const rect=await page.locator('#scene').boundingBox();assert.ok(rect.width>1240&&rect.height>490,JSON.stringify(rect));
    await sameScene();await match('#selected-address',/B36\/U2429/);
    await match('#selected-reading',/0\.792969/);await page.screenshot({path:path.join(out,'space.png')});
    const frameHeight=async()=>(await page.locator('#scene').boundingBox()).height;
    const initialHeight=await frameHeight();await click('#fold');assert.ok(await frameHeight()>initialHeight+100);
    await click('#fold');await click('#grow');assert.ok(await frameHeight()<initialHeight-90);await click('#grow');
    const colored=await image();
    const nativeMlp=require('../../deploy/workspace_data/path-example.json').mlp;
    const bytes=Buffer.from(nativeMlp,'base64'),word=Buffer.alloc(4),n=17408;
    const values=Array.from({length:bytes.length/2},(_,i)=>{word.writeUInt16LE(bytes.readUInt16LE(2*i),2);return word.readFloatLE();});
    const sorted=values.map(Math.abs).sort((a,b)=>a-b);
    const idFront=2416,range=sorted[Math.ceil(sorted.length*.98)-1];
    const t=Math.asinh(3*Math.min(1,Math.abs(values[3*n+idFront])/range))/Math.asinh(3);
    const g=page.locator('#scene'),r=await g.boundingBox(),z=49.875,x=-97.5;
    const scale=Math.min(r.width/850,r.height/320),yaw=-.52,pitch=.49;
    await page.mouse.click(r.x+r.width*.718+scale*(Math.cos(yaw)*x-Math.sin(yaw)*z),r.y+r.height*.55+scale*(Math.sin(pitch)*(Math.sin(yaw)*x+Math.cos(yaw)*z)-Math.cos(pitch)*(4+38*t)));
    await match('#selected-address',/U2416/);
    assert.ok((await read('#panel')).includes(String(values[3*n+idFront])));
    await click('[data-act=locate]');await page.locator('#address').fill('B36/U2429');await page.locator('#address').press('Enter');
    await g.focus();await page.keyboard.press('ArrowRight');await match('#selected-address',/U2430/);
    await page.keyboard.press('ArrowLeft');await match('#panel',/0\.79296875/);await click('[data-tab=run]');
    const area=await g.boundingBox(),cx=area.x+area.width*.48,cy=area.y+area.height*.51;
    await page.mouse.move(cx,cy);await page.mouse.down();await page.mouse.move(cx+80,cy+20,{steps:6});await page.mouse.up();
    assert.notEqual(await image(),colored);await click('[data-act=reset]');await click('[data-tint=false]');assert.notEqual(await image(),colored);
    await click('[data-tint=true]');assert.equal(await image(),colored);
    await click('[data-act=zoom-in]');assert.notEqual(await image(),colored);await click('[data-act=reset]');assert.equal(await image(),colored);
    await click('[data-view=curve]');await sameScene();
    const native=require('../../deploy/workspace_data/path-example.json');
    const buf=Buffer.from(native.hidden,'base64'),tmp=Buffer.alloc(4);
    const rms=(layer,site)=>{let sum=0;for(let i=0;i<5120;i++){tmp.writeUInt16LE(buf.readUInt16LE(((layer*4+site)*5120+i)*2),2);sum+=tmp.readFloatLE()**2;}return Math.sqrt(sum/5120);};
    assert.ok((await read('.marker')).includes(String(Number(rms(37,3).toPrecision(6)))));
    await page.screenshot({path:path.join(out,'live.png')});
    await click('[data-act=playback]');await page.waitForSelector('[data-site="1"][aria-pressed=true]');
    await click('[data-act=playback]');await match('[data-act=playback]',/顺序回放/);await click('[data-site="0"]');await match('#selected-reading',/2\.10938/);
    assert.ok((await read('.marker')).includes(String(Number(rms(37,0).toPrecision(6)))));
    await click('[data-tab=plugin]');await click('[data-tool=MLP]');await match('#panel',/2\.109375/);
    await click('[data-act=plugins]');await page.locator('#extra-plugin').check();await click('[data-act=close]');await click('[data-tool=分布统计]');assert.equal(await page.locator('.hist span').count(),12);
    await click('#full');await click('[data-view=space]');assert.ok(await page.locator('#scene').isVisible());
    await click('[data-act=locate]');await page.locator('#address').fill('B36/U2429');await page.locator('#address').press('Enter');
    await match('#panel',/2\.109375/);await click('[data-act=display]');await sameScene();assert.ok(await page.locator('#dialog').evaluate(d=>d.open&&!d.matches(':modal')));
    await page.locator('[data-setting=grid]').uncheck();await click('[data-act=close]');
    await click('[data-mode=archive]');await sameScene();assert.equal(await page.locator('[data-mode=archive]').getAttribute('aria-pressed'),'true');await click('#full');
    report.checks.push('三维首屏覆盖、同一场景着色与相机复位、真实激活变化；历史采样曲线与源 BF16 逐值复算一致；四位置 MLP、分箱、三维定位、全屏模式和图层可操作');
    await page.locator('#query').fill('B26/H36');await page.locator('#lang-filter').selectOption('英文');
    await click('#grow');await page.screenshot({path:path.join(out,'archive.png')});
    const id='p2983-confirm-000-02';await click('#rec-'+id);await match('.document',/silver/);await sameScene();await match('#selected-address',/H36/);await click('#head-depth');await frame();assert.match(await page.locator('#scene').getAttribute('aria-label'),/H36/);await click('#head-depth');
    await click('[data-act=reproduce]');await match('#dialog-body',/clt_b26_three_cues_v3/);await click('[data-act=close]');
    await click('[data-act=replay]');await click('[data-tab=plugin]');await match('.barrows',/34\.14%/);
    await click('[data-view=heat]');await sameScene();await match('#plot-title',/热力图/);await click('[data-view=space]');await match('#visual-title',/三维/);await click('[data-act=back]');await click('[data-act=back]');
    assert.equal(await page.locator('#query').inputValue(),'B26/H36');assert.equal(await page.locator('#lang-filter').inputValue(),'英文');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'rec-'+id);
    await click('#rec-'+id);await click('[data-act=compare]');await click('[data-act=back]');
    await click('#rec-p2990-confirm-000-02');await click('[data-act=compare]');await match('#dialog-body',/clt_b26_competition_v1/);await match('#dialog-body',/silver/);
    await click('[data-act=close]');await click('[data-act=back]');
    report.checks.push('测试列表按模型、对象、语言查回；复现配置、严格匹配的回放及 Head 数值；筛选、焦点归位及跨运行对照');
    await click('[data-mode=progress]');await sameScene();await page.screenshot({path:path.join(out,'progress.png')});await click('[data-topic=unit]');await match('#selected-address',/U7708/);
    await match('.document',/0\/4/);await click('#case-b23-1');await click('[data-act=replay]');
    await match('#panel',/-0\.6328125/);await sameScene();await match('#selected-address',/U7708/);await click('[data-view=heat]');await page.locator('#chart').focus();await page.keyboard.press('End');
    await match('#panel',/U17407/);await click('[data-act=back]');await click('[data-act=back]');await match('.document',/关键词解释/);
    report.checks.push('研究问题穿透到留出反例、原文、全 17,408 单元热图，再返回证据位置');
    await click('[data-mode=live]');await click('[data-tab=run]');await click('[data-input=draft]');await page.locator('#draft').fill('仅为我的输入');await click('[data-act=prepare]');
    await match('#dialog-body',/自定义输入/);await click('[data-act=close]');await click('[data-act=choose]');
    await click('[data-fill=p2983-confirm-000-02]');assert.ok((await page.locator('#draft').inputValue()).includes('BEGIN'));
    await page.locator('#model').selectOption('Qwen3-4B');await click('[data-tab=plugin]');await click('[data-tool="Logit Lens"]');
    await click('[data-act=lens]');assert.ok(await page.locator('#lens-plot').isVisible());await click('[data-act=close]');
    await page.locator('#model').selectOption('GLM-4-9B');await match('#controls',/未附运行采样/);
    await page.locator('#model').selectOption('Qwen3-14B');assert.ok((await page.locator('#draft').inputValue()).includes('BEGIN'));
    await click('[data-input=example]');await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await click('#grow');if((await page.locator('#grow').innerText())==='缩小面板')await click('#grow');await page.screenshot({path:path.join(out,'mobile.png'),fullPage:true});
    await page.goto(file+'#mode=archive&model=Qwen3-14B&record='+id+'&replay=1');await match('#controls',/回放控制/);
    await page.goto(pathToFileURL(entry).href);await match('#visual-title',/三维/);
    assert.deepEqual(report.errors,[]);assert.deepEqual(report.external,[]);
    report.checks.push('自定义草稿与实测隔离，完整原题载入，多快照、真实 4B 透镜汇总、结构空态、窄屏和离线深链接');report.passed=true;
  }finally{
    await browser?.close();fs.writeFileSync(path.join(out,'review.json'),JSON.stringify(report,null,2)+'\n');
    const resolved=fs.realpathSync.native(temp);assert.equal(path.dirname(resolved),fs.realpathSync.native(scratch));fs.rmSync(resolved,{force:true,recursive:true});
  }
}
verify().then(()=>console.log(report)).catch(e=>{console.error(e);process.exitCode=1;});

