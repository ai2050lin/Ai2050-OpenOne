// Offline DOM smoke test. No browser or external resources.
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path'),assert=require('node:assert/strict')
const base=path.join(__dirname,'result','p4432'),read=name=>fs.readFileSync(path.join(base,name),'utf8')
const html=read('exchange-atlas.html'),els=new Map()
for(const m of html.matchAll(/id="([^"]+)"/g)) {
 assert.ok(!els.has(m[1]))
 const el={value:'0',textContent:'',innerHTML:'',getBoundingClientRect(){return {width:this.width,height:this.height}},
   getContext:()=>({createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),putImageData(){}})}
 els.set(m[1],el)
}
const get=id=>{assert.ok(els.has(id),id);return els.get(id)}
const env={document:{getElementById:get},atob,Float32Array,Uint8Array}
env.window=env
for(const [key,v] of Object.entries({model:'q14',split:'lock',kind:'2',display:'compose'}))get(key).value=v
vm.runInNewContext(read('atlas-data.js'),env)
vm.runInNewContext(html.split('<script>').at(-1).split('</script>')[0],env)
for(const m of ['q14','gem','glm'])for(const split of ['lock','confirm']){
 get('model').value=m;get('split').value=split
 for(const j of ['0','1']){
  get('order').value=j;get('order').onchange()
  for(const id of ['flower','detail','gain','roles','bars','read','address','edits','gate','parameter','links',...(m==='gem'?['check']:[]),...(m==='q14'?['effects','result','paired']:[])]){
   const t=get(id).innerHTML+get(id).textContent
   assert.ok(t.length>5&&!/undefined|NaN|null|0\/0/.test(t),id+' '+t)
  }
 }
 assert.equal(get('path').hidden,m!=='q14')
 for(const a of get('links').innerHTML.matchAll(/href="([^"]+)"/g))assert.ok(fs.existsSync(path.join(base,a[1])))
 for(const k of ['0','1','2']){
  get('kind').value=k;get('kind').onchange()
  const x=env.DATA[m].maps[split+k],c=get('map')
  assert.equal(c.width,x[0].length);assert.equal(c.height,x.length)
  c.onclick({offsetX:0,offsetY:0});assert.ok(get('read').textContent.includes((100*x[0][0]).toFixed(1)+'%'))
 }
 console.log(m,split,'reports, links and three heatmaps passed')
}
get('model').value='q14';get('model').onchange()
for(const key of ['base','sham','compose'])for(const order of ['0','1']){
 get('display').value=key;get('probe').value=order;get('display').onchange()
 const b=Buffer.from(env.FIELDS[key][order],'base64')
 assert.equal(b.length,40*5120*4)
 get('field').onclick({offsetX:123,offsetY:28})
 assert.ok(get('exact').textContent.endsWith(b.readFloatLE((28*5120+123)*4).toPrecision(7)))
 get('block').value=39;get('col').value=5119;get('col').oninput()
 assert.ok(get('exact').textContent.endsWith(b.readFloatLE(b.length-4).toPrecision(7)))
}
console.log('6 native coordinate maps, keyboard and pointer OK')
const fragment=read('exchange-summary.html'), fields=new Map()
for(const m of fragment.matchAll(/id="([^"]+)"/g))fields.set('#'+m[1],{})
const scope={document:{getElementById(id){const el=fields.get('#'+id);el.querySelector=k=>fields.get(k);return el}},window:{addEventListener(k,f){this.restore=f}}}
vm.runInNewContext(fragment.split('<script>')[1].split('</script>')[0],scope)
for(const [code,m] of Object.entries({q:'q14',l:'glm',g:'gem'}))for(const s of ['lock','confirm']){
 fields.get('#ex-set').value=s;fields.get('#ex-model').value=code;fields.get('#ex-model').onchange()
 const r=env.DATA[m],p=r.note.metrics[s],vals=[r.plain.metrics[s].order,...['right','own','wrong','stale','blank'].map(k=>p.table[k].joint)]
 const text=fields.get('#ex-bars').innerHTML
 assert.deepEqual(Array.from(text.matchAll(/class="ex-num">(\d+) \/ (\d+)/g),v=>[+v[1],+v[2]]),vals.map(x=>[x,p.n]))
}
scope.window.restore({detail:{globals:{widgetState:{privateContent:{model:'g',split:'lock'}}}}})
assert.ok(fields.get('#ex-bars').innerHTML.includes('190 / 288'))
console.log('Inline comparison verified against both splits and all models')
