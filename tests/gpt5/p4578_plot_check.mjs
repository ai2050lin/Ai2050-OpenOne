import assert from 'node:assert/strict'
import fs from 'node:fs'
import vm from 'node:vm'
const root=new URL('./result/p4578/',import.meta.url)
const read=p=>fs.readFileSync(new URL(p,root),'utf8')
const html=read('name-reading.html')
assert(html.length<1e6&&!html.includes('__DATA78__')&&!html.includes('https://'))
class E{
  children=[];style={};selectedIndex=0;checked=false
  append(...c){this.children.push(...c)}
  replaceChildren(){this.children=[]}
  addEventListener(k,f){this[k]=f}
}
const selects=[new E(),new E()]
const ui={input:new E(),'#lanes78':new E(),'#key78':new E()}
const document={createElement:()=>new E(),getElementById(id){
  assert(html.includes('id="'+id+'"'))
  return {querySelector:k=>ui[k],querySelectorAll:k=>selects}
}}
const window=new E()
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document,window},{timeout:1000})
const pct=x=>(100*x).toFixed(2)+'%'
let count=0
for(let f of [0,1]){
  const data=JSON.parse(read('analysis/effects'+f+'.json')).groups.all.metrics
  const item=read('analysis/items'+f+'.csv').split(/\r?\n/).find(s=>s.startsWith('ARPA11,0,0,')).split(',').slice(5)
  for(let k=0;k<5;k++){
    const j=[0,2,4,1,3][k],key=['late','reverse','unmask','B13','B13rev'][k]
    const labels=k>=3?['0','N','W','NW','R','NR','WR','NWR']:['0','A','B','AB','C','AC','BC','ABC']
    selects[0].selectedIndex=f
    selects[1].selectedIndex=k
    ui.input.checked=true;ui.input.change()
    const rows=ui['#lanes78'].children.slice(1)
    assert.equal(rows.length,k<2?9:8)
    for(const row of rows){
      const [tag,track,num,color,ci]=row.children
      const arm=tag.textContent==='只换状态'?'inherit':tag.textContent==='基线'?'0':tag.textContent
      const [v,l,h]=data[key+'.'+arm]
      const a=arm==='inherit'?(2-j)*9+7:j*9+labels.indexOf(arm)
      assert.equal('黑蓝棕灰绿橙粉紫红白黄'[+item[a]],color.textContent)
      assert.equal(num.textContent,pct(v));assert.equal(ci.textContent,'['+pct(l)+', '+pct(h)+']')
      assert(parseFloat(track.children[0].style.width)<=100.00001)
      count++
    }
  }
}
console.log('Verified selections, intervals and individual colors',count)
