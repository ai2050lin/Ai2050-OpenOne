import {makeLoader,manualObjects,objectIndex,values,compare,dims} from './objects.js'
import {groupsize} from './cohort.js'

const digest='b0b4b2d014895fe7340a4b2cbadd66db0a6bcc277b5532441c0d09ba30d64ab7'
export async function validate(data,sha,phase=4569){
  if(!data||!globalThis.crypto?.subtle)throw Error('请在本机打开并核对 P'+phase+' 数据。')
  const buf=await crypto.subtle.digest('SHA-256',data)
  if(Array.from(new Uint8Array(buf),v=>v.toString(16).padStart(2,'0')).join('')!==sha)
    throw Error('P'+phase+' 版本或校验值不符。请重选完整数据。')
}
export function identityReader(folders){
  const [current,previous,plants]=folders
  const objects=manualObjects(previous||[],plants||[])
  const find=(files,name)=>files?.find(f=>f.webkitRelativePath.split('/').slice(1).join('/')===name)
  return async key=>{
    if(/^clamp(?:-\d{1,4})?$/.test(key)){
      const index=key==='clamp',n=Number(key.slice(6)),size=623*4
      const f=find(folders[6],'atlas/'+(index?'board.json':'tiles.bin'))
      if(!f||(index?f.size>4*1024**2:f.size!==1752*size||n>=1752))throw Error('请补全 p4576 目录中的 atlas 数据。')
      return (index?f:f.slice(n*size,(n+1)*size)).arrayBuffer()
    }
    if(/^joint(?:-\d{1,4})?$/.test(key)){
      const index=key==='joint',n=Number(key.slice(6)),size=778*4
      const f=find(folders[5],'atlas/'+(index?'board.json':'tiles.bin'))
      if(!f||(index?f.size>4*1024**2:f.size!==1620*size||n>=1620))throw Error('请补全 p4575 目录中的 atlas 数据。')
      return (index?f:f.slice(n*size,(n+1)*size)).arrayBuffer()
    }
    if(/^units(?:-\d{1,4})?$/.test(key)){
      const index=key==='units',n=Number(key.slice(6)),size=20*32*13*4
      const f=find(folders[4],'atlas/'+(index?'board.json':'tiles.bin'))
      if(!f||(index?f.size>4*1024**2:f.size!==1336*size||n>=1336))throw Error('请补全 p4574 目录中的 atlas 数据。')
      return (index?f:f.slice(n*size,(n+1)*size)).arrayBuffer()
    }
    if(/^cross(?:-\d{1,4})?$/.test(key)){
      const index=key==='cross',n=Number(key.slice(6)),size=54112
      const f=find(folders[3],'analysis/'+(index?'board.json':'tiles.bin'))
      if(!f||(index?f.size>4*1024**2:f.size!==1336*size||n>=1336))throw Error('请补全 p4570 目录中的 analysis 数据。')
      return (index?f:f.slice(n*size,(n+1)*size)).arrayBuffer()
    }
    if(key==='namegain'){
      const f=find(current,'specificity/transfer.csv')
      if(!f||f.size>65536)throw Error('请补全 P4569 的交叉救援表。')
      return f.arrayBuffer()
    }
    if(key==='identity'){
      const f=find(current,'measure/identity.json')
      if(!f||f.size>4*1024**2)throw Error('请选择包含 measure 的 p4569 目录。')
      return f.arrayBuffer()
    }
    if(!/^name(vec|cut)-/.test(key))return objects(key)
    const pooled=key.startsWith('namevec'),row=Number(key.slice(8)),pieces=[]
    for(let l=pooled?-1:0;l<8;l++){
      const f=l<0?find(plants,'capture/local/embedding.npy'):find(current,'clock2/local/'+(pooled?'steps':'cutZ')+l+'.npy')
      const size=l<0?20480:pooled?122880:34816
      if(!f||f.size!==128+(l<0?2648:1336)*size)throw Error('请核对 P4569 与 P4563 的原始记录。')
      pieces.push(f.slice(128+row*size,128+(row+1)*size))
    }
    return new Blob(pieces).arrayBuffer()
  }
}
export async function loadIdentity(reader){
  const raw=await reader('identity')
  await validate(raw,digest)
  const info=JSON.parse(new TextDecoder().decode(raw))
  const gains=await reader('namegain')
  await validate(gains,'6fa7b7b93fd93bd647a8e809abab5a62dba715a0c3113a981963b9b6d7b42231')
  const [header,...data]=new TextDecoder().decode(gains).trim().split(/\r?\n/)
  const keys=header.split(',')
  info.transfer=data.map(s=>Object.fromEntries(s.split(',').map((v,i)=>[keys[i],v])))
  const old=await objectIndex(reader)
  if(info.schema!=='name_path.v1'||info.snapshot!==old.snapshot||info.owners.length!==334||
    info.owners.some((p,i)=>[0,1,2,3].some(j=>old.rows[2624+4*i+j].obj!==p.id||old.rows[2624+4*i+j].label!==p.names[j>>1])))
    throw Error('请核对两个版本中名称与物体的顺序。')
  const original=makeLoader(old,reader)
  info.reader=reader
  info.load=async id=>{
    if(!Number.isInteger(id)||id<0||id>=1336)throw Error('物种编号越界。')
    const [row,vec,cut]=await Promise.all([original(id+2624),reader('namevec-'+id),reader('namecut-'+id)])
    await Promise.all([validate(vec,info.spanSha[id]),validate(cut,info.cutSha[id])])
    return {...row,vec:new Float32Array(vec),cut:new Uint16Array(cut)}
  }
  return info
}
export const features={sum:'整段名称',route:'物名路由',value:'物名 V',head:'完整头',gate:'门控输入',z:'门控乘积',delta:'阻断引起的变化',hs:'末片残差'}
export function vectors(row,mode,layer,arm){
  if(mode==='sum'){
    // 0 = embedding, then two positions (post attention, post MLP) times three controls.
    const start=layer?(1+6*Math.floor((layer-1)/2)+3*((layer-1)%2)+arm)*5120:0
    return row.vec.subarray(start,start+5120)
  }
  if(mode!=='delta')return values(row,mode,0,layer)
  const z=values(row,'z',0,layer)
  const bits=new Uint32Array(z.length)
  for(let i=0;i<z.length;i++)bits[i]=row.cut[layer*z.length+i]<<16
  const off=new Float32Array(bits.buffer)
  return z.map((v,i)=>v-off[i])
}
export const dimension=mode=>dims[mode]||(mode==='sum'?5120:17408)
export function shape(u,v,l,unit,detail){
  const base=compare(u,v,l)
  const w=groupsize(u.length)
  if(!detail||w===1)return base
  const offset=Math.floor(unit/w)*w
  const groups=compare(u,v,l,1,offset).groups.slice(0,w)
  return {...base,groups}
}
export function pairIds(owner,q,type,doc){
  const i=4*owner+q
  const alt=type==='same'?i^1:type==='wrong'&&doc.owners[owner].wrong!=null?4*doc.owners[owner].wrong+(q^3):type==='form'?i^2:i^3
  return [i,alt]
}
