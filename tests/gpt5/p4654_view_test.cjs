const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict');
const page=fs.readFileSync(__dirname+'/result/p4654/viewer.html','utf8');
const ui={};for(let hit of page.matchAll(/ id="(\w+)"/g))ui[hit[1]]={add(){}};
ui.model.value='qwen';
vm.runInNewContext(page.split('<script>')[1].split('</script>')[0],{document:{getElementById:k=>ui[k]},Option:class{}});
assert(ui.title.textContent.startsWith('rice '));
for(let model of ['qwen','glm'])for(let j=0;j<38;j++){
 ui.model.value=model;ui.which.value=j;ui.which.onchange();
 const t=ui.title.textContent;
 for (let [k,n]of [['answer',10],['effect',7],['window',9]]){
   assert.equal(ui[k].innerHTML.match(/<tr>/g).length,n);assert(!/undefined|NaN|Infinity/.test(ui[k].innerHTML));
 }
 ui.reverse.onclick();assert.notEqual(ui.title.textContent,t);
 ui.reverse.onclick();assert.equal(ui.title.textContent,t)
}
console.log('76 cases, 152 reverse actions OK')
