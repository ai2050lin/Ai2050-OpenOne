import assert from 'node:assert/strict'
import fs from 'node:fs'
import vm from 'node:vm'
const base=new URL('./result/p4583/',import.meta.url)
const read=p=>fs.readFileSync(new URL(p,base),'utf8')
const html=read('history-error.html')
assert(html.length<1e6&&!html.includes('https://')&&!html.includes(String.fromCharCode(92)))
class El{
  children=[];selectedIndex=0;value=11;clientWidth=320
  append(x){this.children.push(x)}
  replaceChildren(){this.children=[]}
  addEventListener(k,f){this[k]=f}
}
const el=Object.fromEntries(['input','svg','select','#case83','#stepName83','#gap83','#err83','#ca83'].map(k=>[k,new El()]))
const window=new El()
const document={createElement:()=>new El(),getElementById:id=>{assert(html.includes('id="'+id+'"'));return {querySelector:q=>{assert(html.includes(q.replace('#','')));return el[q]}}}}
const s=JSON.parse(read('summary.json')).trace,cmp=JSON.parse(read('causal.json')).results
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document,window},{timeout:1500})
for(const width of [320,736])for(let i=0;i<12;i++)for(let j=0;j<4;j++){
 el.svg.clientWidth=width;el.input.value=i;el.select.selectedIndex=j
 el.input.input();el.select.change()
 assert(el['#stepName83'].textContent.includes('B'+(8+(i>>1))))
 const m=cmp[(j>>1).toString()+(j%2)]
 ;['own','alias','wrong'].forEach((k,n)=>assert(el['#ca83'].children[n].innerHTML.includes((100*m[k].value).toFixed(2)+'%')))
 ;[s.cross_joint.free,s.self_joint.free,s.floor].forEach((a,n)=>assert(el['#err83'].children[n].innerHTML.includes((100*a[i]/s.raw[11]).toFixed(2)+'%')))
 assert(!el.svg.innerHTML.includes('NaN'))
}
console.log('96 states verified in Node VM, no browser or client changes')
