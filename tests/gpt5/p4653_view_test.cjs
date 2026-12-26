// Offline logic exercise, no user browser or client code.
const vm=require("node:vm"),fs=require("fs"),assert=require("assert/strict");
const page=fs.readFileSync(__dirname+"/result/p4653/viewer.html","utf8");
const script=page.split('<script>')[1].split('</script>')[0];
const el={}; for (let k of page.matchAll(/ id="(\w+)"/g))el[k[1]]={add(){}};
el.model.value='qwen';el.frame.value='0';
const c={Option:class{},document:{getElementById:k=>el[k]}};
vm.runInNewContext(script,c);
let count=0;
for (const t of ['qwen','glm'])for(let j=0;j<38;j++)for(let k=0;k<2;k++){
 el.model.value=t;el.object.value=j;el.frame.value=k;el.object.onchange();
 for(const b of ['plot','results','arms'])assert(!/undefined|NaN|Infinity/.test(el[b].innerHTML));
 for(const b of ['results','arms'])assert.equal((el[b].innerHTML.match(/<td class=/g)||[]).length,63);
 assert.equal((el.plot.innerHTML.match(/<polyline/g)||[]).length,5);
 assert.equal((el.results.innerHTML.match(/ chosen/g)||[]).length,9);
 count++;
}
console.log('viewer logic',count,'combinations ok')
