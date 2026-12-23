import {validate} from './identity.js'
const digest='11ca7b21a588d2f35615d1de7b14a357b1eb162ce0105a2327535e9074015fd9'

export async function unitIndex(doc){
  const bytes=await doc.reader('units')
  await validate(bytes,digest,4574)
  const info=JSON.parse(new TextDecoder().decode(bytes))
  if(info.schema!=='source.v1'||info.phase!==4574||info.snapshot!==doc.snapshot||
    info.rows.length!==1336||info.rows.some((r,i)=>r.id!==doc.owners[i>>2].id))
    throw Error('请核对 P4574 的模型和 1,336 题顺序。')
  return info
}
export async function unitRow(doc,index,id){
  if(!Number.isInteger(id)||id<0||id>=1336)throw Error('P4574 题号越界。')
  const bytes=await doc.reader('units-'+id)
  await validate(bytes,index.rows[id].sha,4574)
  if(bytes.byteLength!==33280)throw Error('P4574 行长不符。')
  return new Float32Array(bytes)
}
export function product(row,layer,rank){
  const pos=(layer*32+rank)*13
  const g=row.slice(pos+1,pos+7),u=row.slice(pos+7,pos+13)
  const sigma=1/(1+Math.exp(-g.reduce((a,b)=>a+b,0)))
  return {z:row[pos],g,u,pairs:Array.from(g,a=>Array.from(u,b=>a*sigma*b))}
}
export const sources=['残差','前缀','前片','末片','自身','余差']
export function unitGrid(index,a,b,{mode,layer,rank,side,offset,fp}){
  if(mode==='causal'){
    const {unit}=fp?index.report.precision:index.report
    return ['学名','异名','属内学名','属内异名'].map((title,l)=>{
      const info=l<2?unit.raw:unit.within
      const row=info.dot[l%2]
      return {title,groups:Array.from({length:16},(_,k)=>({
        l,width:1,start:k,r:row[k],t:row[k+16],v:row[k]-row[k+16],
        lo:info.lo[l%2][k],hi:info.hi[l%2][k]
      }))}
    })
  }
  const pair=mode==='source'
  const x=product(a,layer,rank+offset),y=product(b,layer,rank+offset)
  const value=(i,j)=>side===0?i:side===1?j:i-j
  return Array.from({length:pair?6:20},(_,l)=>({
    title:pair?sources[l]:'B'+l,
    groups:Array.from({length:pair?6:16},(_,k)=>{
      const p=(l*32+k+offset)*13
      const s=index.stats[l][k+offset]
      const r=pair?x.pairs[l][k]:mode==='focus'?s[4]:a[p]
      const t=pair?y.pairs[l][k]:mode==='focus'?s[5]:b[p]
      return {l,width:1,start:k,r,t,v:mode==='focus'?1-Math.min(r,t):value(r,t)}
    })
  }))
}
