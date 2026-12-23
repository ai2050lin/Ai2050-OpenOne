import assert from 'node:assert/strict'
import fs from 'node:fs'
import vm from 'node:vm'
const root=new URL('./result/p4579/',import.meta.url)
const read=p=>fs.readFileSync(new URL(p,root),'utf8')
const html=read('qkv-history.html')
assert(html.length<1e6&&!html.includes('__DATA79__')&&!html.includes('https://'))
class E{
  children=[];style={};selectedIndex=0;checked=false
  append(...c){this.children.push(...c)}
  replaceChildren(){this.children=[]}
  addEventListener(k,f){this[k]=f}
}
const selects=[new E(),new E(),new E()]
const ui={input:new E(),'#lanes79':new E(),'#key79':new E()}
const document={createElement:()=>new E(),getElementById(id){
  assert(html.includes('id="'+id+'"'))
  return {querySelector:k=>ui[k],querySelectorAll:k=>selects}
}}
const window=new E()
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document,window},{timeout:1000})
const pct=x=>(100*x).toFixed(2)+'%'
let count=0
for(let f of [0,1]){
 const m=JSON.parse(read('analysis/results'+f+'.json')).scores.all.m
 const item=read('analysis/items'+f+'.csv').split(/\r?\n/).find(s=>s.startsWith('ARPA11,0,0,')).split(',').slice(5)
 for(let k=0;k<4;k++)for(let method=0;method<2;method++){
    const key=['E','EA','F','FA'][k]
    const labels=method?['historyQ','gate','up','both']:['base','Q','K','QK','V','QV','KV','QKV','rotV']
    const offset=method?36+Math.floor(k/2)*9+(k%2)*4:k*9
    ;[f,k,method].forEach((v,i)=>{selects[i].selectedIndex=v})
    ui.input.checked=true;ui.input.change()
    const rows=ui['#lanes79'].children.slice(1)
    assert.equal(rows.length,labels.length)
    rows.forEach((row,i)=>{
       const [tag,track,num,color,ci]=row.children
       const [v,l,h]=m[key+'.'+labels[i]]
       assert.equal('黑蓝棕灰绿橙粉紫红白黄'[+item[offset+i]],color.textContent)
       assert.equal(num.textContent,pct(v))
       assert.equal(ci.textContent,'['+pct(l)+', '+pct(h)+']')
       assert(parseFloat(track.children[0].style.width)<=100.00001)
       count++
    })
 }
}
console.log('16 selections',count,'intervals and individual colors checked')
