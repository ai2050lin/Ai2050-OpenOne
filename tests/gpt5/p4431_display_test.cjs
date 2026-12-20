// Offline smoke test for all atlas selections and typed coordinates, no browser or network.
const fs = require('node:fs'), vm = require('node:vm'), path = require('node:path'), assert = require('node:assert/strict')
const root=path.join(__dirname,'result','p4431')
const read=name=>fs.readFileSync(path.join(root,name),'utf8')
const html=read('coordinate-atlas.html')
const elements=new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(m=>[m[1],{value:0,style:{},innerHTML:'',textContent:'',clientWidth:520,addEventListener(t,f){this[t]=f}}]))
const get=id=>{assert.ok(elements.has(id),id);return elements.get(id)}
const canvas=get('map')
canvas.getContext=()=>({createImageData:(w,h)=>({data:new Uint8ClampedArray(4*w*h)}),putImageData(im){assert.ok(im.data.length>0 && im.data.at(-1)===255)}})
for(const [id,v] of Object.entries({model:'q14',kind:'raw',frame:0,layer:20,coord:0,zoom:1}))get(id).value=v
const sandbox={document:{getElementById:get},atob}
sandbox.window=sandbox
vm.createContext(sandbox)
vm.runInContext(read('atlas-data.js'),sandbox)
vm.runInContext(html.split('<script>').pop().split('</script>')[0],sandbox)
for(const m of ['q14','glm','q4']){
 get('model').value=m;get('model').onchange()
 for(const i of ['example','risk','rates','ordered','diag','widths','arms','mistakes','caution','links']){
  const text=get(i).innerHTML+get(i).textContent
  assert.ok(text.length>3 && !/NaN|undefined/.test(text),i)
 }
 for(const a of get('links').innerHTML.matchAll(/href="([^"]+)"/g))assert.ok(fs.existsSync(path.join(root,a[1])),a[1])
 for(const kind of ['raw','scaled','account'])for(const j of [0,1]){
  get('kind').value=kind;get('frame').value=j;get('zoom').value=1+2*j;get('kind').onchange()
  const data=sandbox.FIELDS[m];assert.equal(canvas.width,data.width);assert.equal(canvas.height,data.levels)
  const bytes=Buffer.from(data[kind][j],'base64');assert.equal(bytes.length,4*canvas.width*canvas.height)
  canvas.click({offsetX:23*(1+2*j),offsetY:140})
  assert.ok(get('value').textContent.endsWith(bytes.readFloatLE(4*(20*canvas.width+23)).toPrecision(7)))
  get('coord').value=canvas.width-1;get('layer').value=canvas.height-1;get('coord').oninput()
  assert.ok(get('value').textContent.endsWith(bytes.readFloatLE(bytes.length-4).toPrecision(7)))
 }
 console.log(m,'6 maps checked, selection, last coordinate and file links OK')
}
