const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert')
const source=fs.readFileSync(__dirname+'/result/p4627/atlas.html','utf8')
const all={}
for(const m of source.matchAll(/<(?:select|table|div|span|button|script)\b[^>]*\bid="([^"]+)"/g)){
  assert(!all[m[1]])
  all[m[1]]={value:'0',innerHTML:'',textContent:'',selectedIndex:0,setAttribute(k,v){this[k]=v}}
}
all.data.textContent=source.match(/type="application\/json">([^<]+)<\/script>/)[1]
all.panel.value='alias';all.stat.value='1';all.attr.value='flower'
const ctx={document:{getElementById:id=>all[id]}}
vm.createContext(ctx)
vm.runInContext(source.split('<script>')[1].split('</script>')[0],ctx,{timeout:3000})
let count=0
for(const panel of ['alias','two','order']) for(let role=0;role<2;role++)for(let stat=0;stat<4;stat++)for(let scale=0;scale<2;scale++){
  for(const [id,v]of Object.entries({panel,role,stat,scale}))all[id].value=String(v)
  all.panel.onchange()
  assert.equal((all.raw.innerHTML.match(/<tr/g)||[]).length,42)
  assert(!/NaN|undefined|Infinity/.test(all.layers.innerHTML+all.raw.innerHTML))
}
for(let pair=0;pair<24;pair++)for(let form=0;form<2;form++)for(let pre=0;pre<2;pre++)for(const k of ['flower','leaf','order'])for(let off of [0,8]){
  all.pair.value=String(pair);all.form.selectedIndex=form;all.pre.selectedIndex=pre;all.attr.value=k;all.wide.value=off
  all.restore.onclick()
  for(const key of ['','e','w','e','r','e','w','e']){
    if(key)all[key].onclick()
    assert(!/NaN|undefined|Infinity/.test(all.individual.innerHTML+all.focus.textContent+all.names.textContent+all.cells.innerHTML+all.facts.innerHTML))
    assert.equal((all.individual.innerHTML.match(/<tr/g)||[]).length,k==='order'?3:12)
    assert.equal((all.cells.innerHTML.match(/class="focus"/g)||[]).length,1)
    count++
  }
}
console.log({states:count,curves:48,check:'DOM logic, no browser screenshots'})
