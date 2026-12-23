// Offline observation only. Index pins the tokenizer, model, row IDs and payload checksums.
const digest = '2f9074cd9a8c1292c2a483cf010b2769c0e737ff856342e53ab5aa34f3116d61'
const count = 2648
export const dimensions = { route: 40, value: 40, head: 40, gate: 17408, z: 17408, reuse: 17408, write:17408, hidden:5120, last:5120 }
const parts = [['view','route',38400],['capture','embedding',20480]]
for (const [kind,layers,units] of [['hs',41,5120],['gate',40,17408],['z',40,17408]]) {
  for(let b=0;b<layers;b++) parts.push(['capture',kind+b,units*4])
}
async function check(data,expected) {
  if (!globalThis.crypto?.subtle) throw Error('请使用本机工作台或 HTTPS 打开图谱。')
  const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256',data))
  if (Array.from(bytes,x=>x.toString(16).padStart(2,'0')).join('')!==expected)
    throw Error('数据版本或校验值不匹配，请重新选择完整的 P4563 目录。')
}
export function folderReader(files) {
  const map=new Map()
  for (const file of files) {
    const location=file.webkitRelativePath.split('/')
    if (location.length===4) map.set(location.slice(1).join('/'),file)
  }
  return async key=>{
    if(key==='columns'){
      const file=map.get('columns/local/norm2.bin')
      return file?.size===40*17408*4?file.arrayBuffer():null
    }
    if(key==='paths') {
      const file=map.get('measure/local/paths.csv')
      return file&&file.size<200000?file.arrayBuffer():null
    }
    if(key==='index') {
      const file=map.get('audit/local/atlas.json')
      if(!file||file.size>12*1024**2) throw Error('请选择包含 audit、view 与 capture 的 p4563 目录。')
      return file.arrayBuffer()
    }
    const pieces=parts.map(([stage,stem,size])=>{
      const file=map.get(stage+'/local/'+stem+'.npy')
      if(!file||file.size!==128+count*size) throw Error('缺少或损坏的数组 '+stem+'，请重新选择完整目录。')
      return file.slice(128+key*size,128+(key+1)*size)
    })
    return new Blob(pieces).arrayBuffer()
  }
}
export async function autoReader(key) {
  if (location.protocol==='file:' && window.ai2050Desktop?.readColorAtlas) {
    const a=await window.ai2050Desktop.readColorAtlas(key)
    if (a) return new Uint8Array(a).buffer
  } else if (['127.0.0.1','localhost','[::1]'].includes(location.hostname)) {
    const res=await fetch('/__local_color_atlas_v1/'+key,{cache:'no-store',headers:{'X-Color-Atlas':'read'},credentials:'omit',redirect:'error'})
    if(res.ok&&res.headers.get('content-type')?.startsWith('application/octet-stream')) return res.arrayBuffer()
    if(!res.ok&&/^clamp/.test(key))throw Error('请检查 p4576/atlas 内的 board.json 和 tiles.bin，或手动选择 p4576。')
    if(!res.ok&&/^joint/.test(key))throw Error('请检查 p4575/atlas 的 board.json 和 tiles.bin，或手动选择 p4575。')
    if(!res.ok&&/^units/.test(key))throw Error('请检查 p4574/atlas 的 board.json 和 tiles.bin，或手动选择 p4574。')
    if(!res.ok&&/^cross/.test(key))throw Error('缺少 P4570 配套数据。请检查 analysis 中的 board.json 和 tiles.bin，或在下方手动选择 p4570。')
    if(res.status===422&&/^(identity|namegain|namecut-|namevec-)/.test(key))throw Error('请检查 P4569 的 measure、specificity、clock2 和 P4563 嵌入原场。')
    if(res.status===422) throw Error(String(key).startsWith('object')?'P4566 单项读取失败，请核对查询数据与原场。':String(key).startsWith('cohort')?'请检查 P4565 索引与单元数据是否完整。':'本机数据不完整，请检查 capture 和 view 的文件版本。')
  }
  return null
}
export async function openAtlas(reader) {
  const raw=await reader('index')
  if(!raw) return null
  await check(raw,digest)
  const catalog=JSON.parse(new TextDecoder().decode(raw))
  if(catalog.schema!=='color_atlas.v1'||catalog.rows.length!==count) throw Error('需要 color_atlas.v1 数据。')
  try{
    const norms=await reader('columns')
    if(!norms)throw Error('缺少 columns/local/norm2.bin，无法核对参数复用。')
    await check(norms,'4fd8444aabe49d7d8c7160040ca063e0a4ff85842af439ad69c415768cfcf429')
    catalog.columns=new Float32Array(norms)
  }catch(error){catalog.columnError=error.message}
  return catalog
}
export async function readPaths(reader) {
  const data=await reader('paths')
  if(!data)throw Error('缺少 measure/local/paths.csv，请选择完整的 p4563 目录。')
  await check(data,'46c4a4ac3b5930480ff7c1f788c507736ebbccc62070dc2aff00a57c8752b45d')
  // This immutable numeric table has no quoted cells.
  const lines=new TextDecoder().decode(data).trim().split(/\r?\n/)
  const fields=lines.shift().split(',')
  return lines.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[fields[i],v])))
}
export async function readRow(reader,catalog,index) {
  const row=catalog.rows[index]
  if(!row) throw Error('无此样本。')
  const buffer=await reader(index)
  if(!buffer||buffer.byteLength!==parts.reduce((s,p)=>s+p[2],0)) throw Error('缺少对应的原始响应。')
  await check(buffer,row.hash)
  let offset=0
  const fields={}
  parts.forEach(([,stem,size],i)=>{
    if(i<2) fields[stem]=new Float32Array(buffer,offset,size/4)
    else {
      const words=new Uint16Array(buffer,offset,size/2)
      const floats=new Float32Array(words.length)
      const bits=new Uint32Array(floats.buffer)
      for(let j=0;j<words.length;j++) bits[j]=words[j]<<16
      fields[stem]=floats
    }
    offset+=size
  })
  return {row,fields}
}
export function at(sample,mode,b,pos) {
  const {fields}=sample
  const n=dimensions[mode]
  if(n===40) {
    const off=(b*2+pos)*120+['route','value','head'].indexOf(mode)
    return Float32Array.from({length:40},(_,j)=>fields.route[off+j*3])
  }
  if(mode==='hidden' && b===0 && pos===0) {
    const r=sample.row.pos
    return fields.embedding.map(x=>x/(r[5]-r[4]+1))
  }
  const arr=fields[(n===5120?'hs':mode==='reuse'||mode==='write'?'z':mode)+b]
  return arr.subarray(pos*n,(pos+1)*n)
}
export function cells(a,b,mode,pos,columns) {
  const paired=mode==='reuse'||mode==='write'
  if(mode==='write'&&columns?.length!==40*17408)throw Error('缺少下投影列范数。')
  const n=dimensions[mode], width=n===40?1:n===5120?128:256
  const result=[]
  for(let l=0;l<(n===5120?41:40);l++) {
    const A=at(a,mode,l,pos),B=at(b,mode,l,pos)
    let sumA=0,sumB=0
    const energy=k=>mode==='write'?columns[l*n+k]:1
    for(let k=0;k<n;k++){sumA+=A[k]*A[k]*energy(k);sumB+=B[k]*B[k]*energy(k)}
    const valid=!paired||(sumA>0&&sumB>0)
    let total=0
    const groups=[]
    for(let start=0;start<n;start+=width){
      let sa=0,sb=0,sd=0,common=0,peak=-1,unit=start
      for(let j=start;j<start+width;j++) {
        const aa=A[j]*A[j],bb=B[j]*B[j]
        const joint=valid&&paired?Math.min(aa/sumA,bb/sumB)*energy(j):0
        const magnitude=paired?joint:aa
        if(magnitude>peak){peak=magnitude;unit=j}
        sa+=aa; sb+=bb; sd+=(A[j]-B[j])**2; common+=joint
      }
      total+=common
      const x=Math.sqrt(sa/width),y=Math.sqrt(sb/width)
      groups.push({l,start,unit,width,x,y,delta:Math.sqrt(sd/width),v:!valid?null:paired?common:x})
    }
    result.push({groups,total:valid?total:null,A,B,sumA,sumB})
  }
  return result
}
