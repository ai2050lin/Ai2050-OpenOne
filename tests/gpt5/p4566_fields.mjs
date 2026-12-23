import assert from 'node:assert/strict'
import {openAsBlob} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import api from '../../frontend/electron/colorAtlas.cjs'
import {makeLoader,manualObjects,objectIndex,loadPrecision,rowId,values,compare,compareLayers,shift,dims,winner} from '../../frontend/src/components/v8/colorAtlas/objects.js'
const root=fileURLToPath(new URL('../../',import.meta.url))
const local=async k=>new Uint8Array(await api.readAtlas(root,k)).buffer
const broken=async k=>{const buf=await local(k);new Uint8Array(buf)[7]^=1;return buf}
for(const k of ['object-3960','object--1','object-12.4','object-1/','../','objects/1','object-1e1'])await assert.rejects(()=>local(k))
const files=[],flowers=[]
async function add(name,k='p4566'){
  const f=await openAsBlob(join(root,'tests/gpt5/result',k,name))
  ;(k==='p4566'?files:flowers).push(Object.assign(f,{webkitRelativePath:k+'/'+name}))
}
await add('atlas/objects.json');await add('atlas/queries.bin');await add('comparison/precision.bin')
for(let i=0;i<20;i++)for(const key of ['hs','gate','z']){
  const name=key+i+'.npy'
  await add('cuda1/local/'+name);await add('capture/local/'+name,'p4563')
}
const folder=manualObjects(files,flowers)
const doc=await objectIndex(local)
assert.deepEqual(doc,await objectIndex(folder))
assert.equal(doc.people.length,498)
const read=makeLoader(doc,local),alt=makeLoader(doc,folder)
for(const loader of [broken,manualObjects([])]){
  await assert.rejects(()=>objectIndex(loader));await assert.rejects(()=>loadPrecision(loader))
  await assert.rejects(()=>makeLoader(doc,loader)(0))
}
await assert.rejects(()=>makeLoader(doc,manualObjects(files))(2624))
const fp=await loadPrecision(local),other=await loadPrecision(folder)
assert.equal(fp(320),null)
for(const i of [0,1,2,3,4,5,6,7,16,319,320,1983,1984,2623,2624,2628,2630,3959]){
  const a=await read(i),b=await alt(i)
  assert.deepEqual(a,b)
  assert.equal(a.phase.length,6)
  assert(a.phase.every(v=>v>=0&&v<=1))
  assert.deepEqual(fp(i),other(i))
  assert.equal(shift(a.score,22),0)
  assert.equal(shift(a.score,30),0)
  if(fp(i))assert.equal(shift(fp(i),22),0)
  assert.equal(winner(a.score,19),winner(a.score,6))
}
const items=await Promise.all([0,1,4,16,1984,2628].map(read))
for(const mode of Object.keys(dims))for(const pos of [0,1]){
  const byLayer=compareLayers(items,mode,pos)
  for(let b=0;b<20;b++){
    const ref=values(items[0],mode,pos,b)
    if(!pos)assert.deepEqual(ref,values(items[1],mode,pos,b))
    for(let j=0;j<items.length;j++){
      const v=values(items[j],mode,pos,b)
      const result=compare(ref,v,j)
      if(result.total==null)continue
      const aa=ref.reduce((s,v)=>s+v*v,0),bb=v.reduce((s,v)=>s+v*v,0)
      const d=1-ref.reduce((s,x,k)=>s+Math.abs(x*x/aa-v[k]**2/bb),0)/2
      assert(Math.abs(result.total-d)<1e-10)
      for(const [k,[max,id]] of Object.entries(result.peaks)){
        if(id===null)continue
        const a=ref[id]**2/aa,b=v[id]**2/bb
        assert(Math.abs(max-(k==='a'?Math.min(a,b):k==='b'?b-a:a-b))<1e-12)
      }
      assert(Math.abs(byLayer[j][b].a-d)<1e-10)
      for(const k of ['b','d'])assert(Math.abs(result.groups.reduce((s,c)=>s+c[k],0)-1+d)<1e-10)
    }
  }
}
assert.equal(compare([1,0],[0,1],0,2).total,0)
assert.equal(compare([1,0],[0,0],0,2).total,null)
assert.equal(rowId(16,1,1,1,1),31)
assert.equal(rowId(2624,1,1,1,1),2627)
console.log('OK manual + local readers, corruption and bounds, reference formulas for all 20 layers at both positions, restoration and precision.')
