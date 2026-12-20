const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert/strict')
const dir=path.join(__dirname,'result','p4433'),read=k=>fs.readFileSync(path.join(dir,k),'utf8')
const getEnv=src=>{
 const m=new Map(),get=k=>{assert.ok(m.has(k),k);return m.get(k)}
 for(const t of src.matchAll(/id="([^"]+)"/g))m.set(t[1],{value:'0',innerHTML:'',textContent:'',clientWidth:800,clientHeight:300,querySelector:q=>get(q.slice(1)),getContext:()=>({createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),putImageData(){}})})
 const env={document:{getElementById:get},atob,Uint8Array,Float32Array,window:null,addEventListener(k,f){this.restore=f}}
 env.window=env
 return {env,get,exec:()=>vm.runInNewContext(src.split('<script>').at(-1).split('</script>')[0],env)}
}
const fragment=read('color-effects.html'),u=getEnv(fragment)
assert.ok(!fragment.includes(String.raw`\n`)&&!fragment.includes(String.raw`\"`))
const readout=JSON.parse(read('q14-readout/conclusion.json'))
u.exec()
for(const p of ['bf','fp'])for(const t of ['natural','edit'])for(const s of ['lock','confirm']){
 for(const [k,v] of Object.entries({split:s,prec:p,mode:t}))u.get('cr-'+k).value=v
 u.get('cr-mode').onchange()
 assert.deepEqual(Array.from(u.get('cr-panel').innerHTML.matchAll(/class="cr-number">([0-9.]+)/g),a=>a[1]),['zero','written','constant','red','column'].map(k=>readout[p][t][s].tab[k].rmse.toFixed(4)))
}
u.env.restore({detail:{globals:{widgetState:{privateContent:{prec:'bf',split:'lock',mode:'edit'}}}}})
assert.ok(u.get('cr-panel').innerHTML.includes('0.0388'))
console.log('eight views and restored state match the archived summary')
if(process.argv.includes('--fragment'))process.exit(0)
const {get,env,exec}=getEnv(read('binding-review.html'))
vm.runInNewContext(read('binding-data.js'),env)
for(const [k,v] of Object.entries({split:'lock',task:'edit',precision:'bf',model:'q14'}))get(k).value=v
exec()
assert.ok(get('example').innerHTML.includes('海港')&&get('example').innerHTML.includes('并列'))
for(const s of ['disc','confirm','lock']){
 get('split').value=s;get('split').onchange()
 for(const k of ['0','1']){
  get('op').value=k;get('op').onchange()
  assert.ok(get('first').innerHTML.includes(env.REPORT.audit[s].forced+' / '+env.REPORT.audit[s].n))
  assert.ok(get('note').textContent.includes(env.REPORT.notes[2*get('trial').value+Number(k)].case_id))
 }
 for(const p of ['fp','bf'])for(const t of ['natural','edit']){
  get('task').value=t;get('precision').value=p;get('precision').onchange()
  if(s!=='disc')assert.ok(get('rmse').innerHTML.includes(readout[p][t][s].tab.red.rmse.toFixed(3)))
 }
 for(const m of ['q14','glm','gem']){
  get('model').value=m;get('model').onchange()
  for(let j=0;j<4;j++){
   get('mask').value=String(j);get('mask').onchange()
   for(const key of ['raw','example','ctrl','cal','rmse','compare','case','contrast','seq','gains','limits','value','links']){
    const t=get(key).innerHTML+get(key).textContent
    assert.ok(t.length>4&&!/undefined|NaN|null/.test(t),key)
   }
  }
  if(s==='lock'){
   const r=env.REPORT.models[m],b=Buffer.from(r.trace,'base64')
   assert.equal(b.length,r.shape[0]*7*r.shape[2]*2)
   for(let j=0;j<7;j++){
    get('boundary').value=String(j);get('boundary').onchange()
    const check=(i,k)=>{
     const v=Buffer.alloc(4);v.writeUInt16LE(b.readUInt16LE(((i*7+j)*r.shape[2]+k)*2),2)
     assert.ok(get('value').textContent.endsWith(v.readFloatLE().toPrecision(7)))
    }
    get('field').onclick({offsetX:400,offsetY:150})
    check(Math.floor(r.shape[0]/2),r.shape[2]/2)
    get('layer').value=r.shape[0]-1;get('coord').value=r.shape[2]-1;get('coord').oninput()
    check(r.shape[0]-1,r.shape[2]-1)
   }
  }
 }
}
for(const link of get('links').innerHTML.matchAll(/href="([^"]+)"/g))assert.ok(fs.existsSync(path.join(dir,link[1])),link[1])
console.log('all model, split, mask, dose and note views, 21 BF16 fields, pointer, keyboard, links passed')
