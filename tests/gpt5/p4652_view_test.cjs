// Test offline artifact with an in-memory DOM shim. Does not check browser rendering.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync(__dirname+"/result/p4652/atlas.html","utf8");
const script=html.split("<script>")[1].split("</script>")[0];
const map={};
class Element {
 constructor(id){this.id=id;this.rows=[];this.cols=[];this.style={};}
 set textContent(x){this.rows=[];this.text=x}
 get textContent(){return this.text}
 insertRow(){const a=new Element();this.rows.push(a);return a}
 insertCell(){const a=new Element();this.cols.push(a);return a}
 appendChild(a){this.child=a}
 click(){this.onclick()}
 add(a){if(this.value===undefined)this.value=a.val}
}
for(const k of html.matchAll(/ id="(\w+)"/g))map[k[1]]=new Element(k[1]);
map.model.value="qwen";map.method.value="G";
const document={getElementById:x=>map[x],createElement:()=>new Element()};
vm.runInNewContext(script,{document,Option:class{constructor(x,v){this.val=v}}});
let runs=0;
for(const model of ['qwen','glm'])for(const m of html.split('id="method"')[1].split('</select>')[0].matchAll(/value="(\w+)"/g))for(let i=0;i<64;i++){
 map.model.value=model;map.method.value=m[1];map.species.value=i;map.model.onchange();
 assert.equal(map.body.rows.length,10);assert.ok(!/NaN|undefined/.test(map.meta.text));
 for(const row of map.body.rows){
  assert.equal(row.cols.length,10);row.cols[0].child.click();
  assert.ok(!/NaN|undefined/.test(map.txt.text+row.cols.slice(1).map(c=>c.text).join(" ")))
 }
 runs++
}
assert.equal(runs,1664);console.log(runs+" combinations, "+runs*10+" context links ok")
