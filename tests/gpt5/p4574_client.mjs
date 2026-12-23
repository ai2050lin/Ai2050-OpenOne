import {preview} from '../../frontend/node_modules/vite/dist/node/index.js'
import {spawn} from 'node:child_process'
import path from 'node:path'
import assert from 'node:assert/strict'
import {writeFile,mkdir} from 'node:fs/promises'
import {setTimeout as pause} from 'node:timers/promises'
import {fileURLToPath} from 'node:url'
const root=fileURLToPath(new URL('../../',import.meta.url))
const out=path.resolve(root,'tests/gpt5/result/p4574/client')
await mkdir(out,{recursive:true})
process.chdir(path.join(root,'frontend'))
const server=await preview({root:process.cwd(),configFile:path.resolve('vite.config.mjs'),preview:{host:'127.0.0.1',port:0,strictPort:false}})
const origin='http://127.0.0.1:'+server.httpServer.address().port
const home=origin+'/workbench?lens=spatial&view=graph&gview=structure&colorAtlas=1'
const exe=process.env.CHROME||'C:/Program Files/Google/Chrome/Application/chrome.exe'
const chrome=spawn(exe,['--headless=new','--no-first-run','--disable-background-networking','--disable-extensions','--no-default-browser-check','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--disable-sync','--disable-component-update','--host-resolver-rules=MAP * ~NOTFOUND,EXCLUDE 127.0.0.1','--user-data-dir='+path.join(root,'tests/gpt5_temp/p4574_chrome'),'about:blank'],{windowsHide:true,stdio:['ignore','ignore','pipe']})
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
  const rect=await ev("(()=>{const r=document.querySelector('.ow-graph').getBoundingClientRect();const b=document.querySelector('.un-proof').getBoundingClientRect();return {x:r.x+scrollX,y:r.y+scrollY,width:r.width+10,height:b.bottom-r.y+7,scale:1}})()")
  if(name==='matrix'){
    await ev("document.querySelector('.un-proof').scrollIntoView({block:'center',behavior:'instant'})")
    await pause(250)
    Object.assign(rect,await ev("(()=>{const r=document.querySelector('.un-proof').getBoundingClientRect();return {x:r.x+scrollX,y:r.y+scrollY,width:r.width,height:r.height}})()"))
  }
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
  const ready="!!document.querySelector('.co-kpi')"
  const select=(name,v)=>ev("(()=>{let el=document.querySelector('select[aria-label="+name+"]');el.value='"+v+"';el.dispatchEvent(new Event('change',{bubbles:true}))})()")
  await until(ready)
  const text=sel=>ev("document.querySelector("+JSON.stringify(sel)+").innerText")
  const loaded="document.querySelectorAll('.ci-grid .co-ribbons button').length"
  await click('跨名形成');await until(loaded+'===17')
  await click('换名同焦点')
  await click('稳定单元与来源')
  const showing="!!document.querySelector('.un-grid canvas')&&!document.querySelector('.un-grid').closest('[hidden]')"
  await until(showing)
  assert((await text('.un-grid aside')).includes('4130'))
  await select('单元排名',14)
  await capture('units')
  await click('两题响应')
  await select('显示数值',2)
  await capture('difference')
  await click('Gate × Up 来源')
  await select('Gate来源',0);await select('Up来源',0)
  await click('后段 FP32 复核')
  await capture('source')
  assert((await text('.un-grid aside')).includes('FP32'))
  await click('B12 功能检验')
  await click('14495')
  await capture('functional')
  await click('原生 BF16')
  await click('Gate × Up 来源')
  await select('单元层',1);await select('单元排名',3)
  await select('单元组',16);await click('二维俯视')
  await click('同属同色错物');await until("document.querySelector('.ci-pair')?.innerText.includes('poet')")
  await until(showing)
  assert.equal(await ev("document.querySelector('select[aria-label=单元层]').value"),'1')
  await click('同名换焦点')
  await send('Page.reload');await until(showing)
  await resize(390,850);await pause(350)
  const overflow=await ev("document.querySelector('.cg-root').scrollWidth-document.querySelector('.cg-root').clientWidth")
  assert(overflow<3,'narrow '+overflow)
  await resize(1480,1050)
  await click('交叉救援与中层读取')
  await until("document.querySelectorAll('.cx-main .co-ribbons button').length===12")
  await click('整段名称');await until(loaded+'===17')
  await click('群体复用');await until("!!document.querySelector('.cg-unit')")
  await click('双题检查');await until("!!document.querySelector('.ca-number')")
  await click('逐物体图谱');await until(ready)
  await click('跨名形成');await until(loaded+'===17')
  blocked=true;await send('Page.reload');await until("!!document.querySelector('.cg-root [role=alert]')")
  blocked=false;await click('重试读取');await until(loaded+'===17')
  const failed=await fetch(origin+'/__local_color_atlas_v1/units')
  assert.equal(failed.status,403);assert.deepEqual(errors,[])
  const log={overflow,errors,blocked:failed.status,retry:true,refresh:true,drill:true,version:(await send('Browser.getVersion')).product}
  console.log(log);await writeFile(path.join(out,'smoke.json'),JSON.stringify(log,null,2))
} finally{
  await send('Browser.close').catch(()=>{})
  server.httpServer.closeAllConnections()
  await server.close()
}
