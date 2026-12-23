import fs from 'node:fs'
import assert from 'node:assert/strict'
import vm from 'node:vm'
const root=new URL('./result/p4577/',import.meta.url)
const read=p=>fs.readFileSync(new URL(p,root),'utf8')
const html=read('mid-name-reading.html')
assert(html.length<1e6&&!html.includes('__PLOT77__')&&!html.includes('https://'))
class Element{
  constructor(){
    this.children=[]
    this.style={}
  }
  append(...args){this.children.push(...args)}
  replaceChildren(){this.children=[]}
  addEventListener(name,fn){this[name]=fn}
  setAttribute(k,v){this[k]=v}
}
const target=new Element()
const selects=[0,1,0].map(selectedIndex=>Object.assign(new Element(),{selectedIndex,selectedOptions:[{textContent:'test'}]}))
const doc={getElementById(id){assert(html.includes('id="'+id+'"'));return {
  querySelectorAll(k){assert.equal(k,'select');return selects},
  querySelector(k){assert.equal(k,'#bars77');return target}
}},createElement:()=>new Element()}
const window=new Element()
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{window,document:doc},{timeout:2000})
const arms=['K','V','A','KV','newline','rest','final','last','prior','late','span']
for(const g of [0,1])for(const f of [0,1])for(const d of [0,1]){
  const raw=JSON.parse(read('analysis/paths'+f+'.json')).groups[g?'old':'new'].arms
  ;[g,f,d].forEach((val,i)=>{selects[i].selectedIndex=val;selects[i].change()})
  assert.equal(target.children.length,arms.length)
  target.children.forEach((row,i)=>{
    const [v,lo,hi]=raw[arms[i]][d].g
    assert.equal(row.children[2].textContent,(100*v).toFixed(1)+'%')
    assert.equal(row.children[3].textContent,'['+(100*lo).toFixed(1)+', '+(100*hi).toFixed(1)+']%')
    const bar=row.children[1].children[0]
    assert(parseFloat(bar.style.left)>=0&&parseFloat(bar.style.width)<=100)
  })
}
console.log('8 selections, 88 estimates and intervals match. Offline logic only.')
