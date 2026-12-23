import {preview} from '../../frontend/node_modules/vite/dist/node/index.js'
import {spawn} from 'node:child_process'
import path from 'node:path'
import assert from 'node:assert/strict'
import {writeFile,mkdir} from 'node:fs/promises'
import {setTimeout as pause} from 'node:timers/promises'
import {fileURLToPath} from 'node:url'
const root=fileURLToPath(new URL('../../',import.meta.url))
const out=path.resolve(root,'tests/gpt5/result/p4563/client')
await mkdir(out,{recursive:true})
process.chdir(path.join(root,'frontend'))
const server=await preview({root:process.cwd(),configFile:path.resolve('vite.config.mjs'),preview:{host:'127.0.0.1',port:0,strictPort:false}})
const origin='http://127.0.0.1:'+server.httpServer.address().port
const home=origin+'/workbench?lens=spatial&view=graph&gview=structure&colorAtlas=1'
const exe=process.env.CHROME||'C:/Program Files/Google/Chrome/Application/chrome.exe'
const chrome=spawn(exe,['--headless=new','--no-first-run','--disable-background-networking','--disable-extensions','--no-default-browser-check','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--disable-sync','--disable-component-update','--host-resolver-rules=MAP * ~NOTFOUND,EXCLUDE 127.0.0.1','--user-data-dir='+path.join(root,'tests/gpt5_temp/p4563_chrome'),'about:blank'],{windowsHide:true,stdio:['ignore','ignore','pipe']})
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
  await ev("document.querySelector("+(name==='paths'?"'.ca-paths'":"'.ow-mode-bar'")+").scrollIntoView({block:'start',behavior:'instant'})")
  await pause(350)
  const rect=await ev("(()=>{const r=document.querySelector('.ow-graph').getBoundingClientRect();const b=document.querySelector('.ca-table').getBoundingClientRect();return {x:r.x+scrollX,y:r.y+scrollY,width:r.width,height:b.bottom-r.y+7,scale:1}})()")
  if(name==='paths')Object.assign(rect,await ev("(()=>{const r=document.querySelector('.ca-paths').getBoundingClientRect();return {x:r.x+scrollX,y:r.y+scrollY,width:r.width,height:r.height}})()"))
  rect.width+=22
  const res=await send('Page.captureScreenshot',{clip:rect,captureBeyondViewport:true,format:'png'})
  await writeFile(path.join(out,name+'.png'),Buffer.from(res.data,'base64'))
}
try{
  const {targetId}=await send('Target.createTarget',{url:'about:blank'})
  sessionId=(await send('Target.attachToTarget',{targetId,flatten:true})).sessionId
  await send('Runtime.enable');await send('Page.enable');await send('Fetch.enable',{patterns:[{urlPattern:'http*'}]})
  const resize=(width,height)=>send('Emulation.setDeviceMetricsOverride',{width,height:width>1000?1400:height,deviceScaleFactor:1,mobile:false})
  await resize(1480,1050)
  await send('Page.navigate',{url:home})
  const ready="!!document.querySelector('.ca-figure canvas')"
  await until(ready)
  const value=()=>ev("document.querySelector('.ca-number').innerText")
  const query=await value()
  console.log(query)
  assert(!query.includes('100.0%'))
  await capture('query')
  await click('成果与方法')
  await until("document.querySelectorAll('.ca-path').length===15")
  assert(await ev("document.querySelector('.ca-paths').textContent.includes('-1.117')"))
  await capture('paths')
  await ev("document.querySelector('.ow-mode-bar').scrollIntoView({block:'start',behavior:'instant'})")
  await click('结构与档案')
  await click('物名末片');await pause(100)
  const name=await value();assert(name.includes('100.0%'))
  await capture('name')
  await click('门控乘积')
  const diff="(()=>{let el=document.querySelector('select[aria-label=显示对象]');el.value='delta';el.dispatchEvent(new Event('change',{bubbles:true}))})()"
  await ev(diff)
  await until("document.querySelector('.ca-key').textContent.includes('全部为零')")
  await click('单元复用')
  await click('先问部位');await pause(160);await until(ready)
  const reverse=await value()
  const span=i=>ev("(()=>{let el=document.querySelector('select[aria-label=显示层段]');el.value='"+i+"';el.dispatchEvent(new Event('change',{bubbles:true}))})()")
  await click('门控乘积');await pause(140);await span(1)
  await capture('difference')
  await span(3);await pause(90)
  assert.equal(await ev("document.querySelector('.ca-range').min"),'8')
  await span(1)
  await click('参数复用');await until("document.querySelector('.ca-number')?.textContent.includes('加权写入')")
  assert(!await ev("document.querySelector('.ca-number').textContent.includes('100.0%')"))
  await capture('weighted')
  await click('门控乘积');await until("!!document.querySelector('select[aria-label=显示对象]')")
  await ev(diff.replace("'delta'","'a'"))
  await click('西瓜与猕猴桃');await pause(160);await until(ready)
  for(const title of ['注意力路由','物名值向量','全头响应','门控输入','门控乘积','嵌入与残差']){
    await click(title);await pause(80);await until(ready)
    if(title==='注意力路由'||title==='门控输入')await capture(title==='注意力路由'?'route':'gate')
  }
  await span(0);await click('二维俯视');await pause(140)
  await until("document.querySelector('.ca-figure canvas').ariaLabel.includes('二维')")
  const pos=await ev("(()=>{let r=document.querySelector('.ca-figure canvas').getBoundingClientRect();return {x:r.x+r.width*.5+3,y:r.y+r.height*.5}})()")
  for(const type of ['mousePressed','mouseReleased'])await send('Input.dispatchMouseEvent',{type,button:'left',clickCount:1,...pos})
  await pause(160)
  const layer=await ev("document.querySelector('input[aria-label=层编号]').value")
  assert.equal(layer,'20')
  await click('分析系统');await pause(140)
  assert.equal(await ev("document.querySelectorAll('.ca-table:last-child tbody tr').length"),41)
  await send('Page.reload');await pause(300);await until(ready)
  assert.equal(await ev("document.querySelector('input[aria-label=层编号]').value"),layer)
  await resize(390,850);await pause(220)
  const overflow=await ev("document.querySelector('.ca-work').scrollWidth-document.querySelector('.ca-work').clientWidth")
  assert(overflow<3,'narrow overflow '+overflow)
  await resize(1480,1050);await click('实时模式');await until("!document.querySelector('.ca-work')")
  await click('颜色知识图谱');await until(ready)
  blocked=true
  await send('Page.reload');await until("!!document.querySelector('.ca-work [role=alert]')")
  assert(!await ev(ready))
  blocked=false
  await click('重试本机读取');await until(ready)
  const failed=await fetch(origin+'/__local_color_atlas_v1/index')
  assert.equal(failed.status,403)
  assert.deepEqual(errors,[])
  const log={query,name,reverse,layer,overflow,errors,paths:15,blocked:failed.status,retry:true,version:(await send('Browser.getVersion')).product}
  console.log(log);await writeFile(path.join(out,'smoke.json'),JSON.stringify(log,null,2))
} finally{
  await send('Browser.close').catch(()=>{})
  server.httpServer.closeAllConnections()
  await server.close()
}
