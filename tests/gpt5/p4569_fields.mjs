import assert from 'node:assert/strict'
import {openAsBlob} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import api from '../../frontend/electron/colorAtlas.cjs'
import {loadIdentity,identityReader,shape,features,pairIds,vectors,dimension} from '../../frontend/src/components/v8/colorAtlas/identity.js'
const root=fileURLToPath(new URL('../../',import.meta.url))
const local=async k=>new Uint8Array(await api.readAtlas(root,k)).buffer
for(const key of ['namevec-1336','namecut-1336','namecut--1','namevec-1.0','namecut-12/','identity/../'])await assert.rejects(()=>local(key))
const files=[[],[],[]]
async function add(idx,name){
  const key=['p4569','p4566','p4563'][idx]
  const f=await openAsBlob(join(root,'tests/gpt5/result',key,name))
  files[idx].push(Object.assign(f,{webkitRelativePath:key+'/'+name}))
}
await add(0,'measure/identity.json')
await add(0,'specificity/transfer.csv')
await add(1,'atlas/objects.json')
await add(1,'atlas/queries.bin')
await add(2,'capture/local/embedding.npy')
for(let i=0;i<8;i++)for(const k of ['cutZ','steps'])await add(0,'clock2/local/'+k+i+'.npy')
for(let i=0;i<20;i++)for(const k of ['hs','gate','z'])await add(2,'capture/local/'+k+i+'.npy')
const doc=await loadIdentity(local)
const manual=await loadIdentity(identityReader(files))
assert.equal(doc.owners.filter(x=>x.strict).length,42)
assert.equal(doc.transfer.find(r=>r.group==='matched'&&r.arm==='alias'&&r.form==='both').correct,'286')
assert.equal(doc.owners.filter(x=>x.pool).length,179)
assert.equal(doc.owners[9].wrong,10)
assert.deepEqual(pairIds(9,0,'alias',doc),[36,39])
assert.deepEqual(pairIds(9,0,'form',doc),[36,38])
assert.deepEqual(pairIds(9,0,'same',doc),[36,37])
assert.deepEqual(pairIds(9,0,'wrong',doc),[36,43])
const bad=key=>async k=>{
  const a=await local(k)
  if(key===k)new Uint8Array(a)[0]^=8
  return a
}
await assert.rejects(loadIdentity(bad('identity')))
await assert.rejects(loadIdentity(bad('namegain')))
for(const k of ['namecut-0','namevec-0','object-2624']){
  const broken=await loadIdentity(bad(k))
  await assert.rejects(broken.load(0))
}
for(const id of [0,36,39,43,1335]){
  const x=await doc.load(id),y=await manual.load(id)
  assert.deepEqual(x,y)
  for(const key of Object.keys(features)){
    const l=key==='sum'?16:7
    const a=vectors(x,key,l,0)
    assert.equal(a.length,dimension(key))
    const c=shape(a,a,l,a.length-1,true)
    if(c.total!=null)assert(Math.abs(c.total-1)<1e-9)
    assert.equal(c.groups.at(-1).start,a.length-1)
  }
}
const [x,y]=await Promise.all([doc.load(36),doc.load(39)])
const [u,v]=[x,y].map(t=>vectors(t,'sum',16,0))
assert(Math.abs(shape(u,v,16,0,false).total-.5217)<.0001)
console.log('P4569 desktop, manual reader, 8 metrics, 4 comparisons and corrupt row guards verified')
