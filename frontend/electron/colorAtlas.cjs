'use strict'
// Local-only, fixed file allowlist. No arbitrary paths and no query-dependent model execution.
const fs = require('node:fs/promises')
const path = require('node:path')
const rows = 2648
const chunks = [['view','route',38400],['capture','embedding',20480]]
for (const [id,count,width] of [['hs',41,5120],['gate',40,17408],['z',40,17408]]) {
  for (let i=0;i<count;i++) chunks.push(['capture',id+i,width*4])
}

// P4566. Query records are local, flower BF16 fields reuse the exact P4563 originals.
async function objectField(root,key){
  const base=path.join(root,'tests','gpt5','result')
  const folder=path.join(base,'p4566')
  async function actual(file){
    const real=await fs.realpath(file)
    if(path.relative(file,real)!=='')throw Error('Unexpected object field path')
    return real
  }
  if(key.startsWith('cross')||key.startsWith('units')||key.startsWith('joint')||key.startsWith('clamp')){
    const clamp=key.startsWith('clamp'),joint=key.startsWith('joint'),count=clamp?1752:joint?1620:1336
    const units=key.startsWith('units')
    const target=clamp?path.join(base,'p4576','atlas'):joint?path.join(base,'p4575','atlas'):units?path.join(base,'p4574','atlas'):path.join(base,'p4570','analysis')
    if(key==='cross'||key==='units'||key==='joint'||key==='clamp'){
      const file=await actual(path.join(target,'board.json'))
      if((await fs.stat(file)).size>4*1024**2)throw Error('Oversized atlas index')
      return fs.readFile(file)
    }
    const row=Number(key.slice(6)),size=clamp?623*4:joint?778*4:units?20*32*13*4:(88+12*40*7*4)*4
    if(!Number.isInteger(row)||row<0||row>=count)throw Error('Invalid atlas row')
    const fd=await fs.open(await actual(path.join(target,'tiles.bin')),'r')
    try{
      if((await fd.stat()).size!==size*count)throw Error('Invalid atlas tiles')
      const buf=Buffer.alloc(size)
      if((await fd.read(buf,0,size,row*size)).bytesRead!==size)throw Error('Short atlas tile')
      return buf
    }finally{await fd.close()}
  }
  if(key==='identity'){
    const file=await actual(path.join(base,'p4569','measure','identity.json'))
    if((await fs.stat(file)).size>4*1024**2)throw Error('Invalid identity index')
    return fs.readFile(file)
  }
  if(key==='namegain'){
    const file=await actual(path.join(base,'p4569','specificity','transfer.csv'))
    if((await fs.stat(file)).size>65536)throw Error('Invalid gate transfer summary')
    return fs.readFile(file)
  }
  if(key.startsWith('namecut-')||key.startsWith('namevec-')){
    const pooled=key.startsWith('namevec-')
    const row=Number(key.slice(8)),stride=17408*2
    if(!Number.isInteger(row)||row<0||row>=1336)throw Error('Invalid name row')
    const data=Buffer.alloc(pooled?20480*49:8*stride)
    let offset=0
    for(let l=pooled?-1:0;l<8;l++){
      const file=await actual(l<0?path.join(base,'p4563','capture','local','embedding.npy'):
        path.join(base,'p4569','clock2','local',(pooled?'steps':'cutZ')+l+'.npy'))
      const size=l<0?20480:pooled?6*20480:stride
      const fd=await fs.open(file,'r')
      try{
        if((await fd.stat()).size!==128+(l<0?2648:1336)*size)throw Error('Invalid name array')
        const r=await fd.read(data,offset,size,128+row*size)
        if(r.bytesRead!==size)throw Error('Short name row')
        offset+=size
      }finally{await fd.close()}
    }
    return data
  }
  if(key==='precision'){
    const file=await actual(path.join(folder,'comparison','precision.bin'))
    if((await fs.stat(file)).size!==2296*32*11*4)throw Error('Invalid FP32 summary')
    return fs.readFile(file)
  }
  if(key==='objects'){
    const file=await actual(path.join(folder,'atlas','objects.json'))
    if((await fs.stat(file)).size>8388608)throw Error('Invalid index')
    return fs.readFile(file)
  }
  const id=Number(key.slice(7))
  if(!Number.isInteger(id)||id<0||id>=3960)throw Error('Invalid object')
  const flower=id>=2624
  const source=flower?path.join(base,'p4563','capture','local'):path.join(folder,'cuda1','local')
  const block=42668
  const data=Buffer.alloc(block+20*(5120+17408*2)*4)
  let offset=0
  async function read(file,size,full,start){
    const fd=await fs.open(await actual(file),'r')
    try{
      if((await fd.stat()).size!==full)throw Error('Unexpected object array size')
      const r=await fd.read(data,offset,size,start)
      if(r.bytesRead!==size)throw Error('Truncated object array')
      offset+=size
    }finally{await fd.close()}
  }
  await read(path.join(folder,'atlas','queries.bin'),block,block*3960,id*block)
  for(let layer=0;layer<20;layer++){
    for(const [key,size] of [['hs',20480],['gate',69632],['z',69632]]){
      await read(path.join(source,key+layer+'.npy'),size,128+(flower?2648:2624)*size,128+(flower?id-2624:id)*size)
    }
  }
  return data
}

async function readAtlas(root, key) {
  if(typeof key==='string'&&/^((?:units|cross|joint|clamp)(?:-\d{1,4})?|identity|namegain|name(?:cut|vec)-\d{1,4}|precision|objects|object-\d{1,4})$/.test(key))return objectField(root,key)
  const group=typeof key==='string'&&/^cohort(?:-\d{1,3}|-mass)?$/.test(key)
  const dir=path.join(root,'tests','gpt5','result',group?'p4565':'p4563')
  async function checked(stage, name, sub='local') {
    const target=path.join(dir,stage,sub,name)
    const real=await fs.realpath(target)
    if (path.relative(target,real)!=='') throw Error('Unexpected atlas path')
    return real
  }
  if(group){
    if(key==='cohort-mass'){
      const file=await checked('','route.json','mass')
      if((await fs.stat(file)).size>131072)throw Error('Unexpected attention summary size')
      return fs.readFile(file)
    }
    const index=await checked('','groups.json')
    if((await fs.stat(index)).size>8*1024**2)throw Error('Invalid group index')
    const data=await fs.readFile(index)
    if(key==='cohort')return data
    // Only a specific, bounded and aligned slice of the local derived field is addressable.
    const doc=JSON.parse(data.toString('utf8'))
    const part=Object.values(doc.slices)[Number(key.slice(7))]
    if(!part)throw Error('Unknown group slice')
    const [offset,size]=part
    if(!Number.isSafeInteger(offset)||offset<0||!Number.isSafeInteger(size)||size<=0||size>4*1024**2||offset%4||size%4)throw Error('Invalid group slice')
    const fd=await fs.open(await checked('','tiles.bin'),'r')
    try {
      if((await fd.stat()).size!==doc.bytes||offset+size>doc.bytes)throw Error('Invalid group field')
      const buf=Buffer.alloc(size)
      const read=await fd.read(buf,0,size,offset)
      if(read.bytesRead!==size)throw Error('Missing group slice')
      return buf
    }finally{await fd.close()}
  }
  if (key==='index'||key==='paths') {
    const file=key==='index'?await checked('audit','atlas.json'):await checked('measure','paths.csv')
    if ((await fs.stat(file)).size>12*1024**2) throw Error('Index too large')
    return fs.readFile(file)
  }
  if(key==='columns'){
    const file=await checked('columns','norm2.bin')
    if ((await fs.stat(file)).size!==40*17408*4) throw Error('Invalid norm table')
    return fs.readFile(file)
  }
  if (!Number.isSafeInteger(key)||key<0||key>=rows) throw Error('Unknown row')
  const buf=Buffer.alloc(chunks.reduce((n,c)=>n+c[2],0))
  let offset=0
  for (const [stage,stem,n] of chunks) {
    const file=await fs.open(await checked(stage,stem+'.npy'),'r')
    try {
      if ((await file.stat()).size!==128+n*rows) throw Error('Unexpected array size')
      const r=await file.read(buf,offset,n,128+n*key)
      if (r.bytesRead!==n) throw Error('Incomplete row')
      offset+=n
    } finally {await file.close()}
  }
  return buf
}

function localAtlas(root) {
  function install(server) {
    server.middlewares.use('/__local_color_atlas_v1',async (req,res)=>{
      res.setHeader('Cache-Control','no-store')
      res.setHeader('Cross-Origin-Resource-Policy','same-origin')
      const host=req.headers.host||''
      const match=/^\/((?:units|cross|joint|clamp)(?:-\d{1,4})?|identity|namegain|name(?:cut|vec)-\d{1,4}|precision|objects|object-\d{1,4}|cohort(?:-\d{1,3}|-mass)?|index|paths|columns|\d{1,4})$/.exec(req.url)
      if (!match || req.method!=='GET' || !['127.0.0.1','::1','::ffff:127.0.0.1'].includes(req.socket.remoteAddress)
        || !/^(?:localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(host)
        || (req.headers.origin && !['http://'+host,'https://'+host].includes(req.headers.origin))
        || req.headers['x-color-atlas']!=='read' || (req.headers['sec-fetch-site']&&req.headers['sec-fetch-site']!=='same-origin')) {
        res.statusCode=403;res.end();return
      }
      try {
        const data=await readAtlas(root,/^\d/.test(match[1])?Number(match[1]):match[1])
        res.setHeader('Content-Type','application/octet-stream')
        res.end(data)
      } catch(e) {res.statusCode=e.code==='ENOENT'?404:422;res.end()}
    })
  }
  return {name:'local-color-atlas',configureServer:install,configurePreviewServer:install}
}
module.exports={localAtlas,readAtlas}
