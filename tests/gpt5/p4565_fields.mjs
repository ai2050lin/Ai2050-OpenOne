import assert from 'node:assert/strict'
import {openAsBlob} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import api from '../../frontend/electron/colorAtlas.cjs'
import {groupReader,loadGroups,loadTile,chartRows,loadMass,strongest} from '../../frontend/src/components/v8/colorAtlas/cohort.js'
import {readRow,cells,openAtlas} from '../../frontend/src/components/v8/colorAtlas/field.js'
const root=fileURLToPath(new URL('../../',import.meta.url))
const local=async k=>new Uint8Array(await api.readAtlas(root,k)).buffer
const files=[]
for(const name of ['local/groups.json','local/tiles.bin','mass/route.json']){
  const blob=await openAsBlob(join(root,'tests/gpt5/result/p4565',name))
  files.push(Object.assign(blob,{webkitRelativePath:'p4565/'+name}))
}
const manual=groupReader(files)
const doc=await loadGroups(local)
const same=await loadGroups(manual)
assert.deepEqual(same,doc)
const mass=await loadMass(local)
assert.deepEqual(mass,await loadMass(manual))
const broken=async k=>{const a=await local(k);new Uint8Array(a)[8]^=1;return a}
for(const reader of [broken,groupReader([]),async()=>null]){
  await assert.rejects(()=>loadGroups(reader))
  await assert.rejects(()=>loadMass(reader))
  await assert.rejects(()=>loadTile(reader,doc,'z-0-12'))
}
for(const key of ['cohort-998','cohort-563','cohort-1.5','cohort--1','cohort/../','cohort-mass/'])await assert.rejects(()=>local(key))
assert.equal(Object.keys(doc.slices).length,563)
const catalog=await openAtlas(local)
assert.equal(catalog.snapshot,doc.snapshot)
assert.equal(catalog.tokenizer,doc.tokenizer)
assert.deepEqual(catalog.rows.map(x=>x.key),doc.rows.map(x=>x.key))
const melon=await readRow(local,catalog,1336)
const hs=cells(melon,melon,'last',0)
assert.equal(hs.length,41)
assert.notDeepEqual(hs[0].A,cells(melon,melon,'hidden',0)[0].A)
assert.deepEqual(hs[1].A,cells(melon,melon,'hidden',0)[1].A)
let n=0
for(const key of Object.keys(doc.slices)){
  const [m,p,b]=key.split('-')
  const tile=await loadTile(manual,doc,key)
  if([0,12,34,39,40].includes(+b))assert.deepEqual(tile,await loadTile(local,doc,key))
  const units=chartRows(doc,m,+p,[+b],tile)
  const sums=chartRows(doc,m,+p,[+b])
  for(const [i,row] of units.entries()){
    const a=sums[i].groups[0]
    if(a.v==null)assert(row.groups.every(c=>c.v==null))
    else assert(Math.abs(row.groups.reduce((s,x)=>s+x.d,0)-a.d)<2e-6)
    n++
    if(i<6&&key==='route-1-12')for(const c of row.groups)
      assert(Math.abs(c.d-mass[doc.groups[i].key].heads[c.start].share)<2e-6)
  }
  if(key==='route-1-12')assert.equal(strongest(tile[0],0,40),3)
  if(key==='z-0-12')assert.equal(strongest(tile[0],0,17408),6754)
}
console.log('OK',n,'group summaries, all slices, local and manual, mass, missing data, corruption, native last token')
