import assert from 'node:assert/strict'
import {fileURLToPath} from 'node:url'
import {readFile} from 'node:fs/promises'
import crypto from 'node:crypto'
import atlas from '../../frontend/electron/colorAtlas.cjs'
import {loadClamp,loadTile,grid76} from '../../frontend/src/components/v8/colorAtlas/clamp.js'
import {identityReader} from '../../frontend/src/components/v8/colorAtlas/identity.js'
const root=fileURLToPath(new URL('../../',import.meta.url))
const doc=JSON.parse(await readFile(root+'tests/gpt5/result/p4569/measure/identity.json','utf8'))
doc.reader=async key=>new Uint8Array(await atlas.readAtlas(root,key)).buffer
const index=await loadClamp(doc)
const base=root+'tests/gpt5/result/p4576/atlas/'
const all=await readFile(base+'tiles.bin')
assert.equal(all.length,2492*1752)
const manual=identityReader([[],[],[],[],[],[],['tiles.bin','board.json'].map(name=>{
  const f=new Blob([name==='tiles.bin'?all:JSON.stringify(index)])
  f.webkitRelativePath='p4576/atlas/'+name
  return f
})])
for(let i=0;i<1752;i++){
  const payload=all.subarray(i*2492,(i+1)*2492)
  const p=index.plants[i>>2]
  assert.equal(crypto.createHash('sha256').update(payload).digest('hex'),index.hashes[i])
  const x=new Float32Array(new Uint8Array(payload).buffer)
  assert(x.every(Number.isFinite))
  const edge=grid76(x,p.match,'edge',false,0)
  assert.equal(edge[0].groups.length,p.match?7:4)
  for(const u of [0,1])for(const fp of [true,false]){
    const grid=grid76(x,p.match,'pred',fp,u)
    const clamp=grid76(x,p.match,'clamp',fp,u)
    for(const row of [...grid,...clamp])assert(Math.abs(row.groups.reduce((s,c)=>s+c.v,0))<1e-5)
    for(let j=0;j<11;j++){
      assert.equal(grid[6].groups[j].v,grid[4].groups[j].v-grid[5].groups[j].v)
      assert.equal(clamp[2].groups[j].v,x[73+Number(fp)*275+14*11+j])
    }
  }
}
for(const i of [0,1,887,1751])assert.deepEqual((await loadTile(doc,index,i)).buffer,await manual('clamp-'+i))
await assert.rejects(()=>loadClamp({...doc,snapshot:'wrong'}))
await assert.rejects(()=>loadTile({...doc,reader:async()=>new ArrayBuffer(2492)},index,1))
for(const bad of ['clamp-1752','clamp-00000','clamp-..','clamp/2','../clamp'])await assert.rejects(()=>atlas.readAtlas(root,bad))
console.log('PASS 1752 rows, predictions and causal columns, availability, hash, bounds and reader parity')
