import {validate} from './identity.js'
export const sha='d9c114d7592654a9968e09c9217aa889975720e0b3f94bd71816fbadad1504e8'
export async function loadClamp(doc){
  const bytes=await doc.reader('clamp')
  await validate(bytes,sha,4576)
  const index=JSON.parse(new TextDecoder().decode(bytes))
  if(index.schema!=='clamp.v1'||index.snapshot!==doc.snapshot||index.plants.length!==438||index.hashes.length!==1752)
    throw Error('P4576 模型或面板不符。')
  return index
}
export async function loadTile(doc,index,id){
  if(!Number.isInteger(id)||id<0||id>=1752)throw Error('P4576 题号越界。')
  const buf=await doc.reader('clamp-'+id)
  await validate(buf,index.hashes[id],4576)
  if(buf.byteLength!==623*4)throw Error('P4576 行长错误。')
  return new Float32Array(buf)
}
export function grid76(x,match,mode,fp,u){
  const pos=73+275*Number(fp)
  const effect=(i,k)=>x[pos+i*11+k]
  const row=(title,l,f,count=11)=>({title,id:l,groups:Array.from({length:count},(_,k)=>({l,start:k,width:1,v:f(k)}))})
  if(mode==='edge'){
    const codes=match?[1,2,3,4,5,6,7]:[1,2,3,6]
    return Array.from({length:8},(_,i)=>row('B'+i,i,k=>x[i*8+codes[k]],codes.length))
  }
  if(mode==='pred')return ['常量','长度','嵌入和','hs[8]','hs[12]','脉冲实测','预测误差'].map((title,i)=>row(title,i,k=>{
    const observed=2*(effect(1+u*2,k)-effect(2+u*2,k))
    const forecast=j=>x[pos+165+22*j+11*u+k]
    return i===5?observed:i===6?forecast(4)-observed:forecast(i)
  }))
  return ['浅层切断','恢复单元','恢复两个','旋转对照','移入单元','移入两个','旋转对照'].map((title,i)=>
    row(title,i,k=>effect([9,12+u,14,10,6+u,8,5][i],k)))
}
