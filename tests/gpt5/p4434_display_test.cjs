const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert/strict')
const dir=path.join(__dirname,'result','p4434'),read=k=>fs.readFileSync(path.join(dir,k),'utf8')
const getEnv=src=>{
 const m=new Map(),get=k=>{assert.ok(m.has(k),k);return m.get(k)}
 for(const t of src.matchAll(/id="([^"]+)"/g))m.set(t[1],{value:'0',innerHTML:'',textContent:'',clientWidth:800,clientHeight:300,querySelector:q=>get(q.slice(1)),getContext:()=>({createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),putImageData(){}})})
 const env={document:{getElementById:get},atob,Uint8Array,Float32Array,window:null,addEventListener(k,f){this.restore=f}}
 env.window=env
 return {env,get,exec:()=>vm.runInNewContext(src.split('<script>').at(-1).split('</script>')[0],env)}
}
const frag=read('history-comparison.html')
assert.ok(!frag.includes(String.raw`\n`)&&!frag.includes(String.raw`\"`))
const u=getEnv(frag.replace('<h3>','<h3 id="3">'))
u.exec()
const {env,get,exec}=getEnv(read('exchange-lab.html'))
vm.runInNewContext(read('exchange-data.js'),env)
for(const [k,v] of Object.entries({split:'lock',mode:'4',condition:'swap'}))get(k).value=v
exec()
const d=env.RESULTS
for(const s of ['confirm','lock']){
 get('split').value=s;get('split').onchange()
 for(const e of ['joint','single']){
  u.get('hc-set').value=s;u.get('hc-endpoint').value=e;u.get('hc-set').onchange()
  const counts=Array.from(u.get('hc-bars').innerHTML.matchAll(/class="hc-number">(\d+) \/ (\d+)/g),v=>[+v[1],+v[2]])
  const t=d.relay.metrics[s]
  assert.deepEqual(counts,['direct','stale','blank','right','fresh','cut_early','cut_late'].map(k=>[t.table[k][e==='joint'?'j6':'correct'],t.n*(e==='joint'?1:6)]))
 }
 for(const k of ['0','1']){
  get('op').value=k;get('op').onchange()
  for(let j=0;j<7;j++){
   get('arm').value=String(j);get('arm').onchange()
   for(const id of ['story','response','result','stage','serialText','generated','serialBars','decomp','repaired','patchBars','gate','parcel','answer','effects','prediction','biasGate','value','pilots','links']){
    const t=get(id).innerHTML+get(id).textContent
    assert.ok(t.length>3&&!/undefined|NaN|null/.test(t),id)
   }
   if(s==='lock')for(let h=0;h<3;h++){
    get('boundary').value=String(h);get('boundary').onchange()
    const b=Buffer.from(d.field[(7*Number(k)+j)*3+h],'base64')
    assert.equal(b.length,41*5120*2)
    const check=(m,n)=>{const v=Buffer.alloc(4);v.writeUInt16LE(b.readUInt16LE(2*(5120*m+n)),2);assert.ok(get('value').textContent.endsWith(v.readFloatLE().toPrecision(7)))}
    get('field').onclick({offsetX:400,offsetY:150});check(20,2560)
    get('layer').value=40;get('coord').value=5119;get('coord').oninput();check(40,5119)
   }
  }
 }
}
u.env.restore({detail:{globals:{widgetState:{privateContent:{split:'lock',endpoint:'joint'}}}}})
assert.ok(u.get('hc-bars').innerHTML.includes('126 / 128'))
for(let i=0;i<12;i++){
 get('keyChoice').value=String(i);get('keyChoice').onchange()
 assert.ok(get('keyRead').textContent.includes('%')&&!/undefined|NaN/.test(get('masses').innerHTML))
 get('repair').value=String(i);get('mode').value=String(i%6);get('condition').value=['swap','initial','explicit'][i%3];get('repair').onchange()
 assert.ok(get('answer').textContent.includes('611'))
}
for(const link of get('links').innerHTML.matchAll(/href="([^"]+)"/g))assert.ok(fs.existsSync(path.join(dir,link[1])),link[1])
console.log('Split, role, history, sequence, restoration and code controls, 42 BF16 fields, keyboard and pointer, links, four inline views OK')
