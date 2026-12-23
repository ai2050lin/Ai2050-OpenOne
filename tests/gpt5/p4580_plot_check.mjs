import assert from 'node:assert/strict'
import fs from 'node:fs'
import vm from 'node:vm'
const root=new URL('./result/p4580/',import.meta.url)
const read=p=>fs.readFileSync(new URL(p,root),'utf8')
const html=read('piece-values.html')
assert(html.length<1e6&&!html.includes('__DATA80__')&&!html.includes('https://'))
class E{
  children=[];style={};selectedIndex=0;checked=false
  append(...c){this.children.push(...c)}
  replaceChildren(){this.children=[]}
  addEventListener(k,f){this[k]=f}
}
const selects=[new E(),new E(),new E()]
const ui={input:new E(),'#lanes80':new E(),'#key80':new E()}
const document={createElement:()=>new E(),getElementById(id){
  assert(html.includes('id="'+id+'"'))
  return {querySelector:k=>ui[k],querySelectorAll:k=>selects}
}}
const window=new E()
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document,window},{timeout:1000})
const pct=x=>(100*x).toFixed(2)+'%'
let count=0
for(let f of [0,1]){
 const data=JSON.parse(read('analysis/stats'+f+'.json')).panels
 const piece=JSON.parse(read('analysis/piece'+f+'.json')).results.all.R
 for(let k of [0,1]) for(let method of [0,1,2,3,4]){
   const labels=['Q','K','QK','V','QV','KV','QKV']
   ;[f,k,method].forEach((v,i)=>{selects[i].selectedIndex=v})
   ui.input.checked=true;ui.input.change()
   const rows=ui['#lanes80'].children.slice(1)
   assert.equal(rows.length,method===4?6:7)
   rows.forEach((row,i)=>{
     const [tag,track,num,color,ci]=row.children
     const [v,l,h]=method===4?piece[i+1][0]:data[method===3?'new':'all'][['all','max','balanced','ranked_minus_ctrl'][method]][labels[i]][k]
     assert.equal(num.textContent,pct(v))
     assert.equal(ci.textContent,'['+pct(l)+', '+pct(h)+']')
     assert(parseFloat(track.children[0].style.width)<=100.00001)
     assert.equal(color.textContent.length,method<2?1:0)
     count++
   })
 }
}
console.log('20 selections',count,'values and intervals verified')
