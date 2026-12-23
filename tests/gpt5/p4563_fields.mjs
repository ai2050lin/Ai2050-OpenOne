import assert from 'node:assert/strict'
import {readFile,readdir} from 'node:fs/promises'
import {openAsBlob} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import api from '../../frontend/electron/colorAtlas.cjs'
import {readRow,cells,openAtlas,folderReader,readPaths} from '../../frontend/src/components/v8/colorAtlas/field.js'
const root=fileURLToPath(new URL('../../',import.meta.url))
const dir=join(root,'tests/gpt5/result/p4563')
const local=async k=>new Uint8Array(await api.readAtlas(root,k)).buffer
const catalog=await openAtlas(local)
assert.equal(catalog.rows.length,2648)
assert.equal(await openAtlas(async()=>null),null)
for(const bad of [-1,1.5,2648,'../','C:/','0'])await assert.rejects(()=>local(bad))
const files=[]
for(const stage of ['audit','view','capture','measure','columns']){
  const base=join(dir,stage,'local')
  for(const name of await readdir(base)){
    if(!/\.npy$|^(atlas\.json|paths\.csv|norm2\.bin)$/.test(name))continue
    const f=await openAsBlob(join(base,name))
    files.push(Object.assign(f,{webkitRelativePath:'p4563/'+stage+'/local/'+name}))
  }
}
const folder=folderReader(files)
const other=await openAtlas(folder)
assert.equal(other.result,catalog.result)
assert.deepEqual(await readPaths(folder),await readPaths(local))
await assert.rejects(()=>openAtlas(folderReader([])))
const a=await readRow(local,catalog,1336),b=await readRow(folder,other,1337)
for(const mode of ['hidden','gate','z','head','value','route','reuse']){
  const raw=cells(a,b,mode,0)
  const q=cells(a,b,mode,1)
  assert.equal(raw.length,mode==='hidden'?41:40)
  assert(raw.every(x=>x.groups.every(g=>g.delta===0)))
  assert(q.some(x=>x.groups.some(g=>g.delta>0)))
  if(mode==='reuse'){
    assert(raw.every(x=>Math.abs(x.total-1)<1e-10))
    assert.equal(q[12].total.toFixed(3),'0.966')
    for(const t of q){
      const distance=t.A.reduce((s,x,i)=>s+Math.abs(x*x/t.sumA-t.B[i]**2/t.sumB),0)
      assert(Math.abs(1-distance/2-t.total)<1e-10)
    }
  }
}
const bad=async k=>{const x=await local(k);new Uint8Array(x)[100]^=1;return x}
await assert.rejects(()=>openAtlas(bad))
await assert.rejects(()=>readRow(bad,catalog,0))
await assert.rejects(()=>readPaths(bad))
const gate=cells(a,b,'gate',0)
assert.equal(catalog.columns.length,40*17408)
assert.deepEqual(catalog.columns,other.columns)
const noNorm=await openAtlas(k=>k==='columns'?null:local(k))
assert(noNorm.columnError&&!noNorm.columns)
const weighted=cells(a,b,'write',1,catalog.columns)
const audit=await readFile(join(dir,'columns/local/watermelon.csv'),'utf8')
for(const row of audit.trim().split(/\r?\n/).slice(1)){
  const [layer,m,order,pos,overlap]=row.split(',')
  if(m==='column'&&order==='NP'&&pos==='query')assert(Math.abs(weighted[+layer].total-Number(overlap))<1e-10)
}
assert.equal(gate[12].A.length,17408)
const paths=await readPaths(local)
assert.equal(paths.length,(29+15)*6)
assert.equal(paths.find(x=>x.metric==='H'&&x.form==='both'&&x.arm==='bcTail').G.slice(0,6),'0.8562')
const csv=await readFile(join(dir,'measure/local/overlap.csv'),'utf8')
assert(csv.includes('NPvsPN'))
console.log('verified local IPC reader + directory files + 8 metrics + identity/zero controls + direct TV + weighted column overlap + missing, modified, invalid indexes + path table')
