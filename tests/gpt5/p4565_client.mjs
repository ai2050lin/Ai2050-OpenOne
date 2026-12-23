import {preview} from '../../frontend/node_modules/vite/dist/node/index.js'
import {spawn} from 'node:child_process'
import path from 'node:path'
import assert from 'node:assert/strict'
import {writeFile,mkdir} from 'node:fs/promises'
import {setTimeout as pause} from 'node:timers/promises'
import {fileURLToPath} from 'node:url'
const root=fileURLToPath(new URL('../../',import.meta.url))
const out=path.resolve(root,'tests/gpt5/result/p4565/client')
await mkdir(out,{recursive:true})
process.chdir(path.join(root,'frontend'))
const server=await preview({root:process.cwd(),configFile:path.resolve('vite.config.mjs'),preview:{host:'127.0.0.1',port:0,strictPort:false}})
const origin='http://127.0.0.1:'+server.httpServer.address().port
const home=origin+'/workbench?lens=spatial&view=graph&gview=structure&colorAtlas=1'
const exe=process.env.CHROME||'C:/Program Files/Google/Chrome/Application/chrome.exe'
const chrome=spawn(exe,['--headless=new','--no-first-run','--disable-background-networking','--disable-extensions','--no-default-browser-check','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--disable-sync','--disable-component-update','--host-resolver-rules=MAP * ~NOTFOUND,EXCLUDE 127.0.0.1','--user-data-dir='+path.join(root,'tests/gpt5_temp/p4565_chrome'),'about:blank'],{windowsHide:true,stdio:['ignore','ignore','pipe']})
const endpoint=await new Promise((resolve,reject)=>{
  let log=''
  chrome.stderr.on('data',b=>{log+=b;const m=log.match(/DevTools listening on (ws:\/\/127\.0\.0\.1:[^\s]+)/);if(m)resolve(m[1])})
  chrome.on('exit',code=>reject(Error('Chrome closed '+code+' '+log.slice(-450))))
})
const socket=new WebSocket(endpoint)
await new Promise((r,e)=>{socket.onopen=r;socket.onerror=e})
const queue=new Map(),errors=[]
let id=0,sessionId,blocked=false
function send(method,params={},session=sessionId){
  const seq=++id
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>reject(Error('CDP timeout '+method)),18000)
    queue.set(seq,v=>{clearTimeout(timer);if(v.error)reject(Error(v.error.message));else resolve(v.result)})
    socket.send(JSON.stringify({id:seq,method,params,sessionId:session}))
  })
}
socket.onmessage=event=>{
  const item=event.data
    const o=JSON.parse(item)
    if(o.id){queue.get(o.id)?.(o);queue.delete(o.id)}
    if(o.method==='Runtime.exceptionThrown')errors.push(o.params.exceptionDetails.exception?.description)
    if(o.method==='Fetch.requestPaused'){
      const {requestId,request}=o.params
      const allowed=request.url.startsWith(origin+'/')&&!request.url.startsWith(origin+'/api/')&&!(blocked&&request.url.includes('/__local_color_atlas_v1/'))
      send(allowed?'Fetch.continueRequest':'Fetch.failRequest',allowed?{requestId}:{requestId,errorReason:'BlockedByClient'}).catch(()=>{})
    }
}
async function ev(expression){
  const res=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true})
  if(res.exceptionDetails)throw Error(res.exceptionDetails.exception.description)
  return res.result.value
}
async function until(q){
  for(let j=0;j<80;j++){if(await ev(q))return;await pause(150)}
  throw Error('Not ready '+q+' '+await ev('document.body.innerText.slice(0,630)')+errors.join(' '))
}
const click=label=>ev("Array.from(document.querySelectorAll('.ow-graph button')).find(b=>b.textContent==="+JSON.stringify(label)+").click()")
async function capture(name){
  await ev("document.querySelector('.ow-mode-bar').scrollIntoView({block:'start',behavior:'instant'})")
  await pause(280)
  const rect=await ev("(()=>{const r=document.querySelector('.ow-graph').getBoundingClientRect();const b=document.querySelector('.ca-panel').getBoundingClientRect();return {x:r.x+scrollX,y:r.y+scrollY,width:r.width+10,height:b.top-r.y+49,scale:1}})()")
  const res=await send('Page.captureScreenshot',{clip:rect,captureBeyondViewport:true,format:'png'})
  await writeFile(path.join(out,name+'.png'),Buffer.from(res.data,'base64'))
}
try{
  const {targetId}=await send('Target.createTarget',{url:'about:blank'})
  sessionId=(await send('Target.attachToTarget',{targetId,flatten:true})).sessionId
  await send('Runtime.enable');await send('Page.enable');await send('Fetch.enable',{patterns:[{urlPattern:'http*'}]})
  const resize=(width,height)=>send('Emulation.setDeviceMetricsOverride',{width,height:width>1000?1920:height,deviceScaleFactor:1,mobile:false})
  await resize(1480,1050)
  await send('Page.navigate',{url:home})
  const ready="!!document.querySelector('.cg-unit')"
  const value=()=>ev("document.querySelector('.cg-kpi').innerText")
  const select=(name,v)=>ev("(()=>{let el=document.querySelector('select[aria-label="+name+"]');el.value='"+v+"';el.dispatchEvent(new Event('change',{bubbles:true}))})()")
  await until(ready)
  const name=await value();assert(name.includes('12.30'))
  await capture('groups')
  await click('B12 路由分解')
  await until("document.querySelector('.cg-mass')?.textContent.includes('-12.48')")
  await capture('route')
  await click('H17')
  await until("document.querySelector('.cg-mass')?.textContent.includes('+9.48')")
  await select('群体对照','3')
  await until("document.querySelector('.cg-mass')?.textContent.includes('+12.59')")
  await select('群体对照','0')
  await click('物名末片');await click('群体 × 层');await click('门控乘积');await until(ready)
  await click('提问末位');await until(ready)
  const query=await value();assert(query.includes('-0.90'))
  await click('二维俯视');await click('物名末片');await until(ready)
  await select('差值色标','layer');await select('群体对照','7');await pause(180)
  assert((await value()).includes('+0.19'))
  await capture('alias')
  const xy=await ev("(()=>{let r=document.querySelector('.ca-figure canvas').getBoundingClientRect();return {x:r.left+r.width*.41,y:r.top+r.height*.3}})()")
  for(const type of ['mousePressed','mouseReleased'])await send('Input.dispatchMouseEvent',{type,button:'left',clickCount:1,...xy})
  await until("document.querySelector('select[aria-label=群体对照]').value!=='7'")
  await click('返回 3D')
  await select('群体对照','0');await click('B0 H14');await until(ready)
  await until("document.querySelector('[aria-label=原生编号]').value==='14'")
  await capture('heads')
  await click('B34 单元 9998');await until(ready)
  await until("document.querySelector('[aria-label=原生编号]').value==='9998'")
  await capture('unit')
  await send('Page.reload');await until(ready)
  assert.equal(await ev("document.querySelector('[aria-label=原生编号]').value"),'9998')
  await click('运行与对照');await until("document.querySelectorAll('.cg-console tbody tr').length===3")
  await click('结构与档案');await click('检查 B 两题')
  await until("!!document.querySelector('.ca-number')")
  assert(await ev("document.querySelector('.ca-grid aside').innerText.includes('9998')"))
  await capture('pair')
  await click('群体复用');await until(ready)
  await click('名称嵌入');await until(ready)
  await click('群体 × 层')
  await click('残差');await until(ready)
  await click('门控输入');await until(ready)
  await click('参数复用');await until(ready)
  await click('分析系统')
  await until("document.querySelectorAll('.cg-console tbody tr').length===40")
  await click('成果与方法');await until("document.querySelector('.cg-console').innerText.includes('五折')")
  await select('差值色标','trim');await click('对数色阶')
  await resize(390,850);await pause(260)
  const overflow=await ev("document.querySelector('.cg-root').scrollWidth-document.querySelector('.cg-root').clientWidth")
  assert(overflow<3,'narrow overflow '+overflow)
  await resize(1480,1050);await click('实时模式');await until("!document.querySelector('.ca-work')")
  await click('颜色知识图谱');await until(ready)
  blocked=true;await send('Page.reload');await until("!!document.querySelector('.cg-root [role=alert]')")
  assert(!await ev(ready))
  blocked=false;await click('重试本机读取');await until(ready)
  const failed=await fetch(origin+'/__local_color_atlas_v1/cohort')
  assert.equal(failed.status,403);assert.deepEqual(errors,[])
  const log={name,query,overflow,errors,blocked:failed.status,retry:true,refresh:true,drill:true,version:(await send('Browser.getVersion')).product}
  console.log(log);await writeFile(path.join(out,'smoke.json'),JSON.stringify(log,null,2))
} finally{
  await send('Browser.close').catch(()=>{})
  server.httpServer.closeAllConnections()
  await server.close()
}
