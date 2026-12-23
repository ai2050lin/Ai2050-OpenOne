import assert from 'node:assert/strict'
import {fileURLToPath} from 'node:url'
import {readFile} from 'node:fs/promises'
import crypto from 'node:crypto'
import atlas from '../../frontend/electron/colorAtlas.cjs'
import {jointIndex,jointRow,layout} from '../../frontend/src/components/v8/colorAtlas/joint.js'
import {identityReader} from '../../frontend/src/components/v8/colorAtlas/identity.js'
const root=fileURLToPath(new URL('../../',import.meta.url))
const doc=JSON.parse(await readFile(root+'tests/gpt5/result/p4569/measure/identity.json','utf8'))
doc.reader=async key=>new Uint8Array(await atlas.readAtlas(root,key)).buffer
const index=await jointIndex(doc)
const base=root+'tests/gpt5/result/p4575/atlas/'
const all=await readFile(base+'tiles.bin')
assert.equal(all.length,3112*1620)
const manual=identityReader([[],[],[],[],[],['tiles.bin','board.json'].map(name=>{
  const f=new Blob([name==='tiles.bin'?all:JSON.stringify(index)])
  f.webkitRelativePath='p4575/atlas/'+name
  return f
})])
for(let i=0;i<1620;i++){
  const payload=all.subarray(i*3112,(i+1)*3112)
  const meta=index.rows[i]
  assert.equal(crypto.createHash('sha256').update(payload).digest('hex'),meta.sha)
  const row={...meta,x:new Float32Array(new Uint8Array(payload).buffer),idNumber:i}
  const early=layout(row,'pieces',0,false,2)
  assert.equal(early.length,8)
  assert.equal(early[0].groups.length,meta.pieces.length)
  assert(early.every(layer=>layer.groups[0].v===0))
  for(const u of [0,1])for(const fp of [true,false]){
    const model=layout(row,'rescue',u,fp,0)
    assert.equal(model.some(l=>l.title==='换焦点'),i<1336)
    assert.equal(model.some(l=>l.title==='错物异名'),meta.match)
    assert(model[2].groups.every(c=>c.v===0))
    for(const level of model)assert(Math.abs(level.groups.reduce((s,c)=>s+c.v,0))<1e-5)
  }
}
for(const i of [0,1335,1336,1619])assert.deepEqual((await jointRow(doc,index,i)).x.buffer,await manual('joint-'+i))
await assert.rejects(()=>jointIndex({...doc,snapshot:'wrong'}))
await assert.rejects(()=>jointRow({...doc,reader:async()=>new ArrayBuffer(3112)},index,1))
for(const bad of ['joint-1620','joint-00000','joint-..','joint/2','../joint'])await assert.rejects(()=>atlas.readAtlas(root,bad))
console.log('PASS 1620 rows, signed scores, masks, hash and bounds, manual and local read parity')
