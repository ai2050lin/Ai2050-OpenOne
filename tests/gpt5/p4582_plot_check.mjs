import assert from 'node:assert/strict'
import fs from 'node:fs'
import vm from 'node:vm'
const root=new URL('./result/p4582/',import.meta.url)
const read=p=>fs.readFileSync(new URL(p,root),'utf8')
const html=read('blind-values.html')
assert(html.length<1e6&&!html.includes('__DATA82__')&&!html.includes('https://'))
class E{
  children=[];style={};selectedIndex=0;checked=false
  append(...c){this.children.push(...c)}
  replaceChildren(){this.children=[]}
  addEventListener(k,f){this[k]=f}
}
const selects=[new E(),new E(),new E()]
const ui={input:new E(),'#lanes82':new E(),'#key82':new E()}
const document={createElement:()=>new E(),getElementById(id){
  assert(html.includes('id="'+id+'"'))
  return {querySelector:k=>ui[k],querySelectorAll:k=>selects}
}}
const window=new E()
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document,window},{timeout:1000})
const pct=x=>(100*x).toFixed(2)+'%'
let count=0
const d=JSON.parse(read("analysis/summary.json"))
for(let f of [0,1]) for(let k of [0,1]) for(let m of [0,1,2]){
 ;[f,k,m].forEach((v,i)=>{selects[i].selectedIndex=v})
 ui.input.checked=true;ui.input.change()
 const rows=ui['#lanes82'].children.slice(1)
 const tab=m===2?d.causal['form'+k+'frame'+f]:d.prediction['AB'[f]]['VD'[m]]
 const keys=m===2?['own','alias','wrong','aliasNorm','wrongNorm','alias-wrong','single']:['emb_simple','emb','read0_simple','read0','roll_current','roll_add','roll_self','roll_conditional']
 assert.equal(rows.length,keys.length)
 rows.forEach((r,i)=>{
  const v=tab[keys[i]], c=r.children
  assert.equal(c[2].textContent,pct(v.value))
  assert.equal(c[3].textContent,String(v.n))
  assert.equal(c[4].textContent,'['+pct(v.ci[0])+', '+pct(v.ci[1])+']')
  count++
 })
}
console.log("12 settings",count,"data/intervals verified")
