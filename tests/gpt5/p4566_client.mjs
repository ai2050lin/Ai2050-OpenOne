import {preview} from '../../frontend/node_modules/vite/dist/node/index.js'
import {spawn} from 'node:child_process'
import path from 'node:path'
import assert from 'node:assert/strict'
import {writeFile,mkdir} from 'node:fs/promises'
import {setTimeout as pause} from 'node:timers/promises'
import {fileURLToPath} from 'node:url'
const root=fileURLToPath(new URL('../../',import.meta.url))
const out=path.resolve(root,'tests/gpt5/result/p4566/client')
await mkdir(out,{recursive:true})
process.chdir(path.join(root,'frontend'))
const server=await preview({root:process.cwd(),configFile:path.resolve('vite.config.mjs'),preview:{host:'127.0.0.1',port:0,strictPort:false}})
const origin='http://127.0.0.1:'+server.httpServer.address().port
const home=origin+'/workbench?lens=spatial&view=graph&gview=structure&colorAtlas=1'
const exe=process.env.CHROME||'C:/Program Files/Google/Chrome/Application/chrome.exe'
const chrome=spawn(exe,['--headless=new','--no-first-run','--disable-background-networking','--disable-extensions','--no-default-browser-check','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--disable-sync','--disable-component-update','--host-resolver-rules=MAP * ~NOTFOUND,EXCLUDE 127.0.0.1','--user-data-dir='+path.join(root,'tests/gpt5_temp/p4566_chrome'),'about:blank'],{windowsHide:true,stdio:['ignore','ignore','pipe']})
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
  const rect=await ev("(()=>{const r=document.querySelector('.ow-graph').getBoundingClientRect();const b=document.querySelector('.ca-panel').getBoundingClientRect();return {x:r.x+scrollX,y:r.y+scrollY,width:r.width+10,height:b.top-r.y+55,scale:1}})()")
  if(name==='effects')Object.assign(rect,await ev("(()=>{const r=document.querySelector('.co-console').getBoundingClientRect();return {x:r.x+scrollX,y:r.y+scrollY,width:r.width,height:r.height}})()"))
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
  const rows=await ev("document.querySelectorAll('.co-ribbons button').length")
  assert.equal(rows,12)
  await capture('objects')
  await click('H17')
  await until("document.querySelector('.co-console').innerText.includes('FP32 为')")
  await capture('effects')
  await click('结构与档案')
  await click('物体 × 层');await click('二维俯视')
  await capture('layers')
  const xy=await ev("(()=>{let r=document.querySelector('.ca-figure canvas').getBoundingClientRect();return {x:r.left+r.width*.55,y:r.top+r.height*.3}})()")
  for(const type of ['mousePressed','mouseReleased'])await send('Input.dispatchMouseEvent',{type,button:'left',clickCount:1,...xy})
  await until("!!document.querySelector('.co-split')")
  await click('返回 3D')
  await click('西瓜与猕猴桃');await click('门控乘积');await click('物名末片')
  await capture('gates')
  await ev("document.querySelector('.co-peaks button').click()")
  await until("document.querySelector('.co-grid aside').innerText.includes('返回全层')")
  await capture('units')
  await click('增强弱响应')
  await until("document.querySelector('.co-figure').innerText.includes('格封顶')")
  await capture('enhanced')
  await click('增强弱响应')
  await select('物体集合','contexts')
  await until("document.querySelectorAll('.co-ribbons button').length===16")
  await select('距离','1')
  await select('语序','1')
  await until(ready);await pause(150)
  const dist=await text('.co-grid aside')
  assert(dist.includes('PN')&&dist.includes('远'))
  await capture('contexts')
  await click('同种换名')
  await until("document.querySelectorAll('.co-ribbons button').length===4")
  await until("document.querySelector('.co-console').innerText.includes('同种换名')")
  await capture('alias')
  await ev("document.querySelectorAll('.co-console > .ca-bar > button')[2].click()");await until("document.querySelector('.co-console')?.innerText.includes('远移')")
  await send('Page.reload');await until("document.querySelectorAll('.co-ribbons button').length===4")
  assert((await text('.co-console')).includes('远移'))
  await click('西瓜与猕猴桃');await until(ready)
  await select('对照物体',320);await until(ready)
  await until("document.querySelector('.co-grid aside')?.innerText.includes('椰子')")
  await select('物体集合','food');await until(ready)
  await click('嵌入与残差');await click('门控输入')
  await resize(390,850);await pause(220)
  const overflow=await ev("document.querySelector('.cg-root').scrollWidth-document.querySelector('.cg-root').clientWidth")
  assert(overflow<3,'narrow overflow '+overflow)
  await resize(1480,1050)
  await click('群体复用');await until("!!document.querySelector('.cg-unit')")
  await click('双题检查');await until("!!document.querySelector('.ca-number')")
  await click('逐物体图谱');await until(ready)
  await click('实时模式');await until("!document.querySelector('.ca-work')")
  await click('颜色知识图谱');await until(ready)
  blocked=true;await send('Page.reload');await until("!!document.querySelector('.cg-root [role=alert]')")
  assert(!await ev(ready))
  blocked=false;await click('重试本机读取');await until(ready)
  const failed=await fetch(origin+'/__local_color_atlas_v1/objects')
  assert.equal(failed.status,403);assert.deepEqual(errors,[])
  const log={rows,overflow,errors,blocked:failed.status,retry:true,refresh:true,precision:true,drill:true,version:(await send('Browser.getVersion')).product}
  console.log(log);await writeFile(path.join(out,'smoke.json'),JSON.stringify(log,null,2))
} finally{
  await send('Browser.close').catch(()=>{})
  server.httpServer.closeAllConnections()
  await server.close()
}
