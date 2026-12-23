import {validate} from './identity.js'
import {compare} from './objects.js'
const digest='58c531a9d10174d65dfd2b4bf8ae32de529385cfbe0ecde673e92104825feedd'
export async function crossIndex(doc){
  const bytes=await doc.reader('cross')
  await validate(bytes,digest,4570)
  const info=JSON.parse(new TextDecoder().decode(bytes))
  if(info.schema!=='cross.v2'||info.phase!==4570||info.snapshot!==doc.snapshot||
     info.rows.length!==1336||info.rows.some((r,i)=>r.id!==doc.owners[i>>2].id||r.tail.length!==7))
    throw Error('P4570 与 P4569 的模型或题序不一致。')
  return info
}
export async function crossRow(doc,info,id){
  if(!Number.isInteger(id)||id<0||id>=1336)throw Error('P4570 题号越界。')
  const data=await doc.reader('cross-'+id)
  await validate(data,info.rows[id].sha,4570)
  return {...info.rows[id],values:new Float32Array(data)}
}
export const measures=['B8–19 · 读整段','只读末片','整段加权 V','末片加权 V','B0–7 · 分词片写入变化']
export function crossMap(a,b,mode,query){
  const tokens=mode===4
  const width=tokens?Math.max(a.name.length,b.name.length):40
  return Array.from({length:tokens?8:12},(_,l)=>{
    const get=r=>Float64Array.from({length:width},(_,i)=>tokens?r.values[l*11+i]:r.values[88+((l*40+i)*7+query)*4+mode])
    const x=get(a),y=get(b)
    const cells=compare(x,y,l,1)
    return {...cells,x,y,title:'B'+(tokens?l:8+l)}
  })
}
