import {preview} from '../../frontend/node_modules/vite/dist/node/index.js'
import {spawn} from 'node:child_process'
import path from 'node:path'
import assert from 'node:assert/strict'
import {writeFile,mkdir} from 'node:fs/promises'
import {setTimeout as pause} from 'node:timers/promises'
import {fileURLToPath} from 'node:url'
const root=fileURLToPath(new URL('../../',import.meta.url))
const out=path.resolve(root,'tests/gpt5/result/p4570/client')
await mkdir(out,{recursive:true})
process.chdir(path.join(root,'frontend'))
const server=await preview({root:process.cwd(),configFile:path.resolve('vite.config.mjs'),preview:{host:'127.0.0.1',port:0,strictPort:false}})
const origin='http://127.0.0.1:'+server.httpServer.address().port
const home=origin+'/workbench?lens=spatial&view=graph&gview=structure&colorAtlas=1'
const exe=process.env.CHROME||'C:/Program Files/Google/Chrome/Application/chrome.exe'
const chrome=spawn(exe,['--headless=new','--no-first-run','--disable-background-networking','--disable-extensions','--no-default-browser-check','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--disable-sync','--disable-component-update','--host-resolver-rules=MAP * ~NOTFOUND,EXCLUDE 127.0.0.1','--user-data-dir='+path.join(root,'tests/gpt5_temp/p4570_chrome'),'about:blank'],{windowsHide:true,stdio:['ignore','ignore','pipe']})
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
  const rect=await ev("(()=>{const r=document.querySelector('.ow-graph').getBoundingClientRect();const b=document.querySelector('.cx-evidence').getBoundingClientRect();return {x:r.x+scrollX,y:r.y+scrollY,width:r.width+10,height:b.bottom-r.y+7,scale:1}})()")
  if(name==='matrix'){
    await ev("document.querySelector('.cx-evidence').scrollIntoView({block:'center',behavior:'instant'})")
    await pause(250)
    Object.assign(rect,await ev("(()=>{const r=document.querySelector('.cx-evidence').getBoundingClientRect();return {x:r.x+scrollX,y:r.y+scrollY,width:r.width,height:r.height}})()"))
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
  await click('交叉救援与中层读取')
  const showing="document.querySelectorAll('.cx-main .co-ribbons button').length"
  await until(showing+'===12')
  await until("document.querySelector('.cx-evidence')?.innerText.includes('26.50%')")
  await capture('matrix')
  await click('中层 K/V');await select('中层提问位置',4)
  assert((await text('.cx-evidence')).includes('20.36%'))
  await capture('middle')
  await click('七个提问位置')
  assert.equal(await ev("document.querySelectorAll('.cx-strip button').length"),7)
  await ev("document.querySelectorAll('.cx-strip button')[0].click()")
  assert.equal(await ev("document.querySelector('select[aria-label=中层提问位置]').value"),'0')
  await capture('queries')
  await click('B0–7 · 分词片写入变化');await until(showing+'===8')
  await click('hs[8] 位置')
  assert((await text('.cx-evidence')).includes('99.79%'))
  await select('读取编号',2);await capture('positions')
  await click('异名交叉')
  await select('交叉组','strict')
  await select('交叉方向','taxon')
  assert((await text('.cx-evidence')).includes('42 种'))
  await click('只读末片');await click('二维俯视')
  await click('同属同色错物');await until("document.querySelector('.ci-pair')?.innerText.includes('poet')")
  await click('同名换焦点')
  await send('Page.reload');await until(showing+'===12')
  await resize(390,850);await pause(350)
  const overflow=await ev("document.querySelector('.cg-root').scrollWidth-document.querySelector('.cg-root').clientWidth")
  assert(overflow<3,'narrow '+overflow)
  await resize(1480,1050)
  await click('整段名称');await until(loaded+'===17')
  await click('群体复用');await until("!!document.querySelector('.cg-unit')")
  await click('双题检查');await until("!!document.querySelector('.ca-number')")
  await click('逐物体图谱');await until(ready)
  await click('跨名形成');await until(loaded+'===17')
  blocked=true;await send('Page.reload');await until("!!document.querySelector('.cg-root [role=alert]')")
  blocked=false;await click('重试读取');await until(loaded+'===17')
  const failed=await fetch(origin+'/__local_color_atlas_v1/cross')
  assert.equal(failed.status,403);assert.deepEqual(errors,[])
  const log={overflow,errors,blocked:failed.status,retry:true,refresh:true,drill:true,version:(await send('Browser.getVersion')).product}
  console.log(log);await writeFile(path.join(out,'smoke.json'),JSON.stringify(log,null,2))
} finally{
  await send('Browser.close').catch(()=>{})
  server.httpServer.closeAllConnections()
  await server.close()
}
