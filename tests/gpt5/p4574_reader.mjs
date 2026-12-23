import assert from 'node:assert/strict'
import {fileURLToPath} from 'node:url'
import {readFile} from 'node:fs/promises'
import crypto from 'node:crypto'
import atlas from '../../frontend/electron/colorAtlas.cjs'
import {unitIndex,unitRow,unitGrid,product} from '../../frontend/src/components/v8/colorAtlas/unitField.js'
import {identityReader} from '../../frontend/src/components/v8/colorAtlas/identity.js'
const root=fileURLToPath(new URL('../../',import.meta.url))
const doc=JSON.parse(await readFile(root+'tests/gpt5/result/p4569/measure/identity.json','utf8'))
doc.reader=async key=>new Uint8Array(await atlas.readAtlas(root,key)).buffer
const index=await unitIndex(doc)
const a=await unitRow(doc,index,0),b=await unitRow(doc,index,1335)
const base=root+'tests/gpt5/result/p4574/atlas/'
const all=await readFile(base+'tiles.bin')
assert.equal(all.length,33280*1336)
for(let i=0;i<1336;i++)assert.equal(crypto.createHash('sha256').update(all.subarray(i*33280,(i+1)*33280)).digest('hex'),index.rows[i].sha)
const manual=identityReader([[],[],[],[],['tiles.bin','board.json'].map(name=>{
  const f=new Blob([name==='tiles.bin'?all:JSON.stringify(index)])
  f.webkitRelativePath='p4574/atlas/'+name
  return f
})])
assert.deepEqual(await manual('units-1335'),b.buffer)
await assert.rejects(()=>unitIndex({...doc,snapshot:'wrong'}))
await assert.rejects(()=>unitRow({...doc,reader:async()=>new ArrayBuffer(33280)},index,1))
for(const bad of ['units-1336','units-00000','units-..','units/2','../units']){
  assert.equal(await atlas.readAtlas(root,bad).catch(()=>null),null)
}
for(const offset of [0,16])for(const mode of ['focus','active','source']){
  const opt={mode,offset,layer:12,rank:0,side:2}
  const grid=unitGrid(index,a,b,opt)
  const swapped=unitGrid(index,b,a,opt)
  for(const row of grid)for(const c of row.groups){
    const v=swapped[c.l].groups[c.start].v
    assert(Math.abs(mode==='focus'?c.v-v:c.v+v)<1e-10)
  }
  if(mode==='source'){
    const exp=product(a,12,offset).z-product(b,12,offset).z
    assert(Math.abs(grid.flatMap(r=>r.groups).reduce((s,c)=>s+c.v,0)-exp)<.01)
  }
}
console.log('1336 hashes, manual/IPC parity, invalid inputs, model mismatch, signed swaps and source checks passed')
