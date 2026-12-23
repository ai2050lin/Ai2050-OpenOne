import {groupsize} from './cohort.js'

const indexHash='72971f0c2db3e2184a8cd3a5c0441ac9632c4981c40078602f7feb865555b748'
const size=42668
const recordSize=size+20*(5120+2*17408)*4
export const modes={route:'物名路由',value:'物名 V',head:'完整头',gate:'门控输入',z:'门控乘积',hs:'嵌入与残差'}
export const dims={route:40,value:40,head:40,gate:17408,z:17408,hs:5120}
const stride=5120+2*17408
export function manualObjects(files,flowers){
  const map=new Map()
  for(const list of [files,flowers])for(const f of list||[]){
    const name=f.webkitRelativePath.split('/').slice(1).join('/')
    if(/^(atlas|cuda1|capture|comparison)\//.test(name))map.set(name,f)
  }
  return async key=>{
    if(key==='precision'){
      const f=map.get('comparison/precision.bin')
      return f?.size===2296*32*11*4?f.arrayBuffer():null
    }
    if(key==='objects'){
      const index=map.get('atlas/objects.json')
      if(!index||index.size>8388608)throw Error('请选择包含 atlas 和 cuda1 的 p4566 目录。')
      return index.arrayBuffer()
    }
    const q=map.get('atlas/queries.bin')
    if(!q||q.size!==size*3960)throw Error('缺少 P4566 提问响应文件。')
    const id=Number(key.slice(7)),plant=id>=2624
    const parts=[q.slice(id*size,(id+1)*size)]
    for(let l=0;l<20;l++)for(const k of ['hs','gate','z']){
      const f=map.get((plant?'capture':'cuda1')+'/local/'+k+l+'.npy')
      const width=dims[k]*4,at=128+(plant?id-2624:id)*width
      if(!f||f.size!==128+width*(plant?2648:2624))throw Error(plant?'植物复用旧原场，请补选 p4563 目录。':'请重新选择完整的 p4566 目录。')
      parts.push(f.slice(at,at+width))
    }
    return new Blob(parts).arrayBuffer()
  }
}
async function checked(buf,hash){
  if(!buf)throw Error('本机未挂载 P4566 图谱。')
  if(!globalThis.crypto?.subtle)throw Error('请在本机客户端或 HTTPS 环境查看。')
  const d=new Uint8Array(await crypto.subtle.digest('SHA-256',buf))
  if(Array.from(d,c=>c.toString(16).padStart(2,'0')).join('')!==hash)throw Error('图谱校验失败，请检查 P4566 和植物原场的版本。')
}
export async function objectIndex(reader){
  const raw=await reader('objects')
  await checked(raw,indexHash)
  const doc=JSON.parse(new TextDecoder().decode(raw))
  if(doc.schema!=='color_object.v1'||doc.record!==size||doc.bytes!==recordSize||doc.rows.length!==3960)throw Error('图谱形状错误。')
  doc.people=doc.rows.flatMap((r,index)=>index<2624?index%16?[]:[index]:index%4?[]:[index])
  return doc
}
export async function loadPrecision(reader){
  const raw=await reader('precision')
  await checked(raw,'47a0ac5a657f204bdc58fb455df14cadc1c8892b2044ec8f83b647303ccc210a')
  const a=new Float32Array(raw)
  return i=>{
    if(i>=320&&i<1984)return null
    const j=i<320?i:i-1664
    return a.subarray(j*352,(j+1)*352)
  }
}
export function makeLoader(doc,reader){
  const cache=new Map()
  async function load(i){
    const bytes=await reader('object-'+i)
    if(bytes?.byteLength!==recordSize)throw Error('未找到当前物体。请检查 p4566 和植物原始记录 p4563。')
    await checked(bytes,doc.rows[i].sha)
    return {id:i,row:doc.rows[i],route:new Float32Array(bytes,0,9600),score:new Float32Array(bytes,38400,352),
      power:new Float32Array(bytes,38400+352*4,37),trace:new Float32Array(bytes,38400+(352+37)*4,672),
      phase:new Float32Array(bytes,size-24,6),field:new Uint16Array(bytes,size)}
  }
  return i=>{
    if(!cache.has(i)){
      if(cache.size>=30)cache.delete(cache.keys().next().value)
      cache.set(i,load(i).catch(e=>{cache.delete(i);throw e}))
    }
    return cache.get(i)
  }
}
export function rowId(obj,form,part,pn,far){
  return obj+(obj<2624?8*form+4*pn+2*far+part:2*form+part)
}
export function values(x,mode,pos,b){
  const n=dims[mode],a=new Float32Array(n)
  if(n===40){
    const start=(b*2+pos)*120+['route','value','head'].indexOf(mode)
    for(let j=0;j<n;j++)a[j]=x.route[start+j*3]
  }else{
    const start=b*2*stride+(mode==='hs'?0:mode==='gate'?10240:10240+34816)+pos*n
    const bits=new Uint32Array(a.buffer)
    for(let i=0;i<n;i++)bits[i]=x.field[start+i]<<16
  }
  return a
}
function sumsq(a){
  let s=0
  for(let i=0;i<a.length;i++)s+=a[i]*a[i]
  return s
}
// Keep the native common term before merging neighboring IDs. Unshared mass is directional.
export function compare(u,v,block,granularity,offset=0){
  const su=sumsq(u),sv=sumsq(v),width=granularity||groupsize(u.length)
  const parts=[]
  const peaks={a:[0,null],b:[0,null],d:[0,null]}
  let shared=0
  for(let start=offset;start<u.length;start+=width){
    let a=0,b=0,d=0,max=-1,peak=start
    for(let j=start;j<Math.min(u.length,start+width);j++){
      const x=u[j]*u[j]/(su||1),y=v[j]*v[j]/(sv||1),m=Math.min(x,y)
      a+=m;b+=y-m;d+=x-m
      if(!granularity&&su&&sv){
        if(m>peaks.a[0])peaks.a=[m,j]
        if(y-m>peaks.b[0])peaks.b=[y-m,j]
        if(x-m>peaks.d[0])peaks.d=[x-m,j]
      }
      if(Math.max(x,y)>max){max=Math.max(x,y);peak=j}
    }
    const valid=su>0&&sv>0
    parts.push({l:block,start,width,peak,v:valid?a+b+d:null,a:valid?a:null,b:valid?b:null,d:valid?d:null})
    shared+=a
  }
  return {groups:parts,peaks,total:su&&sv?Math.min(shared,1):null}
}
export function compareLayers(items,mode,pos){
  return items.map((obj,l)=>Array.from({length:20},(_,i)=>{
    const u=values(items[0],mode,pos,i),v=values(obj,mode,pos,i)
    const {total}=compare(u,v,l,u.length)
    return {l,start:i,width:1,peak:i,a:total,b:total==null?null:1-total,d:total==null?null:1-total,v:total}
  }))
}
export function winner(score,j){
  const a=score.subarray(j*11,j*11+11),max=Math.max(...a)
  return a.indexOf(max)===a.lastIndexOf(max)?a.indexOf(max):-1
}
export function shift(score,j){
  let d=0,s=0
  for(let u=0;u<11;u++){
    const v=score[11*j+u]-score[u];s+=v;d+=v*v
  }
  return Math.max(0,d-s*s/11)
}
