const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const page=fs.readFileSync(__dirname+'/result/p4705/inspect.html','utf8');
const refs=Object.fromEntries(Array.from(page.matchAll(/id="(\w+)"/g),m=>[m[1],{selectedIndex:0,replaceChildren(...rows){this.rows=rows}}]));
refs.source.textContent=page.match(/application\/json">(.+?)<\/script>/s)[1];
const document={getElementById:id=>refs[id], createElement(){return {cells:[],insertCell(){let el={};this.cells.push(el);return el}}}};
vm.runInNewContext(page.match(/<script>(.+?)<\/script>/s)[1],{document});
assert.equal(refs.row.value,183);
assert.ok(refs.prompt.textContent.includes("iron spoon"));
refs.next.onclick();assert.equal(refs.row.value,184);
refs.prev.onclick();assert.equal(refs.row.value,183);
for(let m=0;m<3;m++){
  refs.model.selectedIndex=m;refs.model.onchange();
  for(let j=0;j<512;j++){
    refs.row.onchange({target:{value:j}});
    assert.equal(refs.values.rows.length,11);
    for(let row of refs.values.rows){
      assert.equal(row.cells.length,6);
      assert.ok(row.cells.slice(1).every(c=>Number.isFinite(Number(c.textContent))));
    }
  }
  if(!refs.fail.disabled){
    refs.fail.onclick();assert.ok(refs.summary.textContent.includes('增益 -'));
  }
}
console.log('Offline table logic verified for 1536 rows');
