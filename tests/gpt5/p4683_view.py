"""Self-contained local explorer. No connection to the desktop client."""
from p4683_atlas import *
import json
def dataset(tag):
    f=np.load(B/f'{tag}_fit.npz')
    d=B/tag[0]
    data=read(B/f'{tag}.json')
    rows=data['rows'][:data['n']]
    _,s,t=labels(rows)
    ix=np.arange(len(rows))
    site=np.load(d/'site.npz')
    y=dict(np.load(d/'arms.npz'))
    feature=np.load(d/'forecast20.npz')['role'][:,22:33]
    y['prediction']=feature
    def small(x):return np.round(x.astype(float),4).tolist()
    z={}
    for k in ['zero','J','order','shift','align','bodyK','bodyV','bodyKV','tailKV','allKV','prediction']+['order'+format(j,'03b') for j in range(8)]:
        m=endpoint(y[k],s,t)
        z[k]=[small(m['margin']),m['win'].tolist(),m['third'].tolist()]
    zz=np.load(d/'last.npy',mmap_mode='r')
    curve=[]
    for h in zz[1:]:
        r=h[ix^1]-h[ix]
        p=r/np.maximum(np.linalg.norm(r,axis=1,keepdims=True),1e-10)
        curve.append((p*p[ix^2]).sum(1))
    return dict(arms=z,curve=small(np.array(curve).T),ids=f['sel'][0].tolist(),
        site=[small(site[k][:,:64]) for k in ['g0','u0','plus1g','plus1u','plus0g','plus0u']],
        scale=small(f['scale'][0]),slot=[r['slot'] for r in rows],last=[len(r['ids'])-1 for r in rows])
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>P4683 · 换序与重读</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:25px;max-width:1220px;background:#eff3f5;color:#193347;font:15px/1.6 system-ui,'Microsoft Yahei'}h1,h3{margin:5px 0 10px}small,footer{color:#516878}header{letter-spacing:1px;color:#147870;font-weight:650}
section,article{background:white;border:1px solid #d8e0e7;border-radius:12px;padding:17px;margin:12px 0}
main{display:grid;grid-template-columns:1fr 1fr;gap:15px}main article{margin:0}
select,button{padding:7px 10px;font:inherit;border:1px solid #b4c2cd;border-radius:6px;background:#fff;color:#193347;max-width:100%;margin:3px;cursor:pointer}
button.active{background:#163d51;color:#fff}pre{padding:10px;background:#edf5f4;white-space:pre-wrap;font-size:14px}
.row{display:grid;grid-template-columns:105px 1fr 55px 64px;gap:8px;align-items:center;font-size:14px;padding:4px 0;font-variant-numeric:tabular-nums}
.track{background:#f3f6f7;height:15px;position:relative}.track::before{content:'';position:absolute;left:50%;height:100%;border-left:1px solid #9eb2bc}.bar{position:absolute;height:100%}
#heat{display:grid;grid-template-columns:repeat(32,1fr);gap:3px;margin:10px 0}#heat button{border:0;border-radius:3px;height:24px;margin:0;padding:0;min-width:0}
#heat .chosen{outline:2px solid #182e40}b{color:#126863}footer{padding:8px}
@media(max-width:850px){main{grid-template-columns:1fr}#heat{grid-template-columns:repeat(16,1fr)}body{padding:10px}}
</style>
<header>AI2050　 /　 P4683　 ·　 双模型本地实测</header><h1>只换语序，颜色还能读出来吗？</h1>
<section><select id="model"><option>Qwen3-14B</option><option>GLM-4-9B</option></select>
<select id="object"></select><button id="frame">更换问法</button><button id="order">交换陈述顺序</button><button id="role">切换部位</button>
<pre id="input"></pre><div id="meta"></div></section>
<main><article><h3>末位操作与后续缓存</h3><small>目标色减最强其余色。右侧为十一色赢家。</small><div id="bars"></div><p id="third"></p></article>
<article><h3>B28 联合消融与救援</h3><small>对换序直移状态，按注意力、Gate、Up 顺序，1 保留变化，0 恢复原值。</small><div id="cube"></div>
<h3>跨序问法差分的余弦</h3><svg viewBox="0 0 420 104" id="line" style="width:100%"></svg><small>hs[1] 到 hs[40]，上下界 ±1，横线为 0，竖线为 hs[28]。仅作状态观察。</small></article></main>
<section><h3>固定同一个 +d，逐个检查 64 个敏感单元</h3><small>独立于上方换序干预。点击色块查看乘积变化。蓝绿色为正，橙色为负，以开发 RMS 两倍为饱和点。上排在前。</small>
<div id="heat"></div><select id="unit"></select><span id="terms"></span></section>
<footer>仅含本轮 1,728 个新输入，数字显示已舍入。候选单元按各自开发集排序。末位移植使用另一问真实状态，提前预报仅用原问题面与 hs[20] 及更早状态。未修改模型参数。</footer>
<script>
const pack=DATA,$=s=>document.getElementById(s),cn=['黑','蓝','棕','灰','绿','橙','粉','紫','红','白','黄']
let n=8,unit=0
for(let i=0;i<pack.rows.length;i+=8){let r=pack.rows[i];$('object').add(new Option((r[3]+1)+' · '+r[0].split('\\n')[1].slice(12),i))}
$('object').onchange=()=>{n=+$('object').value+(n%8);draw()}
$('model').onchange=()=>{unit=0;draw()};$('unit').onchange=()=>{unit=$('unit').selectedIndex;draw()}
for(let [k,v] of [['frame',4],['order',2],['role',1]])$(k).onclick=()=>{n=n^v;draw()}
function draw(){
let a=pack.data[$('model').selectedIndex],r=pack.rows[n],z=a.arms,fmt=x=>(x>0?'+':'')+x.toFixed(3)
$('input').textContent=r[0];$('object').value=n-n%8
$('meta').textContent='行 '+n+'　角色词 '+a.slot[n]+'　末位 '+a.last[n]+'　原色 '+cn[r[1]]+' → 目标 '+cn[r[2]]+'　换序对照行 '+(n^2)
let max=Math.max(...Object.values(z).map(v=>Math.abs(v[0][n])),.01)
function bar(k,name){let v=z[k][0][n],w=Math.abs(v)*50/max;return '<div class="row"><span>'+name+'</span><div class="track"><div class="bar" style="left:'+(v<0?50-w:50)+'%;width:'+w+'%;background:'+(v<0?'#bc5c29':'#15847d')+'"></div></div><span>'+v.toFixed(2)+'</span><span>'+cn[z[k][1][n]]+'</span></div>'}
$('bars').innerHTML=Object.entries({zero:'原问',J:'同序联合',order:'换序直移',shift:'均值平移',align:'平移后反射',bodyK:'描述段 K',bodyV:'描述段 V',bodyKV:'描述段 KV',tailKV:'问尾 KV',allKV:'全前文 KV',prediction:'直移提前预报'}).map(([k,v])=>bar(k,v)).join('')
$('cube').innerHTML=Array.from({length:8},(_,i)=>{let label=i.toString(2).padStart(3,'0');return bar('order'+label,label)}).join('')
$('third').textContent=r[1]==r[2]?'同材保护行，第三色不适用。':'最高第三色　换序直移实测 '+cn[z.order[2][n]]+'　预报 '+cn[z.prediction[2][n]]
$('line').innerHTML='<path d="M8 52H410 M285 5V99" stroke="#b0bdca"/><polyline fill="none" stroke="#167975" stroke-width="2.5" points="'+a.curve[n].map((v,i)=>(8+i*10.25)+','+(52-46*v)).join(' ')+'"/>'
$('heat').innerHTML='';$('unit').innerHTML=''
for(let i=0;i<64;i++){let [g,u,G,U]=a.site.map(x=>x[n][i]),v=G*U-g*u,b=document.createElement('button')
b.title='B28 / '+a.ids[i]+' '+fmt(v);b.setAttribute('aria-label',b.title)
b.style.background='rgba('+(v<0?'189,85,34':'18,127,119')+','+Math.min(1,.05+Math.abs(v)/Math.max(2*a.scale[i],.00001))+')'
if(i==unit)b.className='chosen';b.onclick=()=>{unit=i;draw()};$('heat').appendChild(b);$('unit').add(new Option('B28 / '+a.ids[i]))}
$('unit').selectedIndex=unit
let [g,u,G,U,H,V]=a.site.map(x=>x[n][unit])
$('terms').textContent=' 门变化 '+fmt((G-g)*u)+'　值变化 '+fmt((U-u)*g)+'　联合 '+fmt((G-g)*(U-u))+'　总变化 '+fmt(G*U-g*u)+'　撤去注意力变化后 '+fmt(H*V-g*u)
}
draw()</script></html>"""
if __name__=='__main__':
    doc=read(B/'qwen.json')
    items=doc['rows'][:doc['n']]
    a,s,t=labels(items)
    pack=dict(rows=[[r['text'],int(i),int(j),r['group']] for r,i,j in zip(items,s,t)],data=[dataset(tag) for tag in models])
    (B/'atlas.html').write_text(page.replace('DATA',json.dumps(pack,separators=(',',':'))),'utf8')
