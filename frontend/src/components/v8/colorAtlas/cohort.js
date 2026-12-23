// P4565. Each column in the field is an expectation of paired minima, not a mean activation.
export const manifest='27e9cc0046c545e99e0590cdf71182256e601f7fe963a8a43d6f4a28c34fc132'
export const metrics={
  mean:['名称嵌入','全部物名词片的嵌入均值。仅 L0，独立于前文。'],
  hs:['残差','L0 是当前位置单个词片嵌入。L1 起为该位置的逐层状态。'],
  route:['注意力路由','分给严格在前的物名词片的注意力质量，在 40 头上的平方份额。单片物名末位缺测。'],
  value:['物名 V','各头回看物名的加权值向量范数，取 O 投影前。单片物名末位缺测。'],
  head:['完整头','各头读取所有可见词片后的输出范数，取 O 投影前。'],
  gate:['门控输入','门控预激活的平方份额。'],
  z:['门控乘积','SiLU(gate) × up 的平方份额。正负信息见余弦与双题原值。'],
  write:['参数复用','乘积平方按下投影列范数平方加权。未计列间抵消，表示共同调用强度。']
}
export const pp=x=>x==null?'缺测':(x>0?'+':'')+(100*x).toFixed(2)+' pp'
export const pct=x=>x==null?'缺测':(x*100).toFixed(2)+'%'
export const num=x=>x==null?'缺测':String(Number(Number(x).toPrecision(4)))
export const groupsize=n=>n===40?1:n===5120?128:256
export const axis=n=>n===40?'H':n===5120?'坐标':'单元'
const decode=async (bytes,hash)=>{
  if(!bytes)throw Error('本机未挂载群体数据。')
  if(!globalThis.crypto?.subtle)throw Error('请在本机工作台或 HTTPS 下打开图谱。')
  const a=new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))
  if(Array.from(a,x=>x.toString(16).padStart(2,'0')).join('')!==hash)
    throw Error('P4565 校验失败，请选择同一版本的完整目录。')
}
export function groupReader(files){
  const locate=name=>Array.from(files).find(f=>f.webkitRelativePath.split('/').slice(1).join('/')==='local/'+name)
  const index=locate('groups.json'),field=locate('tiles.bin')
  return async (key,doc,entry)=>{
    if(key==='cohort-mass'){
      const file=Array.from(files).find(f=>f.webkitRelativePath.split('/').slice(1).join('/')==='mass/route.json')
      return file&&file.size<=131072?file.arrayBuffer():null
    }
    if(key==='cohort'){
      if(!index||index.size>8388608||!field)throw Error('请选择包含 local/groups.json 和 local/tiles.bin 的 p4565 目录。')
      return index.arrayBuffer()
    }
    if(field.size!==doc.bytes)throw Error('P4565 单元数据长度不符。')
    return field.slice(entry[0],entry[0]+entry[1]).arrayBuffer()
  }
}
export async function loadGroups(reader){
  const bytes=await reader('cohort')
  await decode(bytes,manifest)
  return JSON.parse(new TextDecoder().decode(bytes))
}
export async function loadMass(reader){
  const bytes=await reader('cohort-mass')
  await decode(bytes,'985f3a3906e99f139538286793f007370473758cd80e16b1a331207e75382a86')
  return JSON.parse(new TextDecoder().decode(bytes)).data
}
export async function loadTile(reader,doc,key){
  const entry=doc.slices[key],size=doc.modes[key.split('-')[0]]
  if(!entry)throw Error('该层或位置未采集。')
  const buf=await reader('cohort-'+Object.keys(doc.slices).indexOf(key),doc,entry)
  await decode(buf,entry[2])
  if(buf.byteLength!==entry[1]||buf.byteLength!==size*8*doc.groups.length)throw Error('单元数据形状不匹配。')
  const tile=new Float32Array(buf)
  return entry[3].map(([n,,a,b],i)=>{
    if(!n)return null
    const arms=[0,1].map(side=>tile.subarray((2*i+side)*size,(2*i+side+1)*size))
    for(const [k,arm] of arms.entries()){
      const total=arm.reduce((s,v)=>s+v,0)
      if(!Number.isFinite(total)||Math.abs(total-(k?b:a))>2e-6)throw Error('分项与整层读数不一致。')
    }
    return arms
  })
}
export function chartRows(doc,mode,pos,layers,tile){
  const width=groupsize(doc.modes[mode])
  return doc.groups.map(({title},l)=>{
    const point=(start,width,a,b)=>({l,start,width,a,b,d:a==null?null:a-b,v:a==null?null:(a+b)/2})
    if(!tile)return {title,groups:layers.map(b=>{
      const row=doc.slices[[mode,pos,b].join('-')][3][l]
      return point(b,1,row[2],row[3])
    })}
    const arms=tile[l]
    const groups=[]
    for(let i=0;i<doc.modes[mode];i+=width){
      const sum=k=>arms?arms[k].subarray(i,i+width).reduce((s,x)=>s+x,0):null
      groups.push(point(i,width,sum(0),sum(1)))
    }
    return {title,groups}
  })
}
export function strongest(arms,start,width){
  if(!arms)return start
  let max=-1,idx=start
  for(let i=start;i<start+width;i++){
    const x=Math.abs(arms[0][i]-arms[1][i])
    if(x>max){max=x;idx=i}
  }
  return idx
}
