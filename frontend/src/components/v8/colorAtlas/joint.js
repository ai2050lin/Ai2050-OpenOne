import {validate} from './identity.js'
const sha='97742658d043b80a90e9fa8d810ab103b7ed938548cebb5b761ef5f07621ea51'
export async function jointIndex(doc){
  const data=await doc.reader('joint')
  await validate(data,sha,4575)
  const index=JSON.parse(new TextDecoder().decode(data))
  if(index.schema!=='joint.v1'||index.snapshot!==doc.snapshot||index.rows.length!==1620||
    index.rows.some((r,j)=>j<1336&&r.id!==doc.owners[j>>2].id))throw Error('P4575 模型或物名顺序不符。')
  return index
}
export async function jointRow(doc,index,id){
  if(!Number.isInteger(id)||id<0||id>=1620)throw Error('P4575 题号越界。')
  const meta=index.rows[id],data=await doc.reader('joint-'+id)
  await validate(data,meta.sha,4575)
  if(data.byteLength!==3112)throw Error('P4575 数据行长不符。')
  return {...meta,idNumber:id,x:new Float32Array(data)}
}
export const metrics=['注意力写入','MLP 写入','切前一片','切首片','切全部前片']
export const names=['黑','蓝','棕','灰','绿','橙','粉','紫','红','白','黄']
export function layout(row,mode,u,fp,metric){
  const rescue=mode==='rescue'
  const arms=[[2+u,'单独阻断'],[4,'联合阻断'],[1,'原样恢复']]
  if(row.idNumber<1336)arms.push([5+u,'换焦点'])
  arms.push([7+u,'同物异名'])
  if(row.match)arms.push([9+u,'错物异名'])
  arms.push([11+2*u,'正脉冲'],[12+2*u,'负脉冲'])
  return (rescue?arms: Array.from({length:8},(_,i)=>[i,'B'+i])).map(([id,title],l)=>({
    title,id,groups:Array.from({length:rescue?11:row.pieces.length},(_,k)=>({
      l,start:k,width:1,v:row.x[rescue?448+165*Number(fp)+id*11+k:(id*11+k)*5+metric]
    }))
  }))
}
