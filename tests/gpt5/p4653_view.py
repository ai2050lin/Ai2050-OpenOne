"""Offline two-dimensional scientific report. No calls into the client."""
from p4653_geometry import *
def series(tag):
    q=read(B/'qualification.json')
    x=np.load(B/(tag[0]+'3')/'effects.npz')['y'].transpose(1,0,2,3).astype('d')
    cal=np.load(B/(tag[0]+'3')/'cal.npz')
    base=np.load(B/(tag[0]+'4')/'steps.npz')['base'].astype('d')
    y=np.load(B/(tag[0]+'4')/'binding.npz')['y'].astype('d')
    z=np.concatenate([base[:,None],x,y.transpose(1,0,2,3)],1)
    assert np.isfinite(z).all()
    return dict(score=np.round(z,5).tolist(),pick=(1+cal['pick']).tolist(),winner=z.argmax(-1).tolist())
html="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>三个名字，同一种颜色？ · P4653</title>
<style>
body{background:#f4f6f6;color:#153746;font:15px/1.65 'Microsoft YaHei',sans-serif;max-width:1100px;margin:auto;padding:24px 4%}header{border-top:5px solid #205367;padding-top:10px}
h1,h2{line-height:1.35;margin:10px 0}h2{font-size:18px}p,small{color:#4a646d;margin:6px 0}
label{display:inline-grid;gap:4px;margin:12px 12px 8px 0;color:#375265}
section{background:white;padding:18px 22px;margin:16px 0;border:1px solid #dde6e7;border-radius:7px}
select{max-width:80vw;background:white;border:1px solid #9aafb5;border-radius:5px;padding:8px 14px;color:#183b4e;font:inherit}
table{width:100%;border-collapse:collapse;text-align:center;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:7px;border:2px solid white}
th{background:#f0f4f4}td:first-child,th:first-child{text-align:left}
.wrap{overflow:auto}td.hot{background:#ffede1;color:#943b17}td.cold{background:#dceef9;color:#075f86}td.neutral{background:#f5f8f8}
td.chosen{outline:2px solid #176351;outline-offset:-2px}
svg{width:100%;min-width:600px;display:block}svg text{font:14px 'Microsoft YaHei';fill:#334f57}
</style>
<header><small>P4653　/　跨名身份和同色保护　·　本地可复核数据</small><h1>只教一个英文名，另外两个名字也会变蓝吗？</h1>
<p>训练仅用目标英文名的第一种问法。六个剂量均从原模型独立装入同一份两步增量。按训练题选定的剂量用深绿框标出。</p></header>
<label>模型<select id="model"><option value="qwen">Qwen3-14B</option><option value="glm">GLM-4-9B</option></select></label>
<label>目标物体<select id="object"></select></label>
<label>问法<select id="frame"><option value="0">第一问 · The typical color is</option><option value="1">改写 · Its usual color is</option></select></label>
<section><h2 id="title"></h2><p id="guard"></p>
<div class="wrap"><svg id="plot" viewBox="0 0 920 286" role="img" aria-label="新色对其余十色最高分的领先"></svg></div>
<p>纵轴为蓝色减去最强其他颜色的分数。超过零才会答蓝色。横轴按实测档位排列，连线不表示中间剂量已经实测。</p></section>
<section><h2>每个剂量下的赢家</h2><div class="wrap"><table id="results"></table></div><p>浅蓝表示目标改成蓝色，浅橙表示保护对象改答或目标出现其他新答案。鼠标停在格子上可读出领先幅度。</p></section>
<section><h2>同剂量下换一种学习方法</h2><div class="wrap"><table id="arms"></table></div>
<p>差异增强用到了同色配对对象的梯度。名称学习只调整中文名称的嵌入，使其第八层状态接近正确或错误的同色英文名称。单独名称学习列用于核对它本身是否改变答案。西语未用于训练。</p>
<p>三对象六题在两模型中原本全对才进入严格分母。筛选后的成功率不代表所有物体。十一色内的胜负不等于自由生成。完整方法见同目录 method.md。</p></section>
<script>
const d=__DATA__,el=id=>document.getElementById(id),palette='黑 蓝 棕 灰 绿 橙 粉 紫 红 白 黄'.split(' '),axis=['原始','¼','½','1','2','4','8'];
let options=el('object');d.dirs.forEach((o,i)=>options.add(new Option(d.names[o.a][1]+' · '+d.names[o.a][0]+(o.strict?'':' *'),i)));
options.value=String(d.dirs.findIndex(o=>d.names[o.a][0]==='rice'));
function show(){
 const k=+options.value,p=d.dirs[k],m=d[el('model').value],z=m.score[k],winner=m.winner[k],f=+el('frame').value,chosen=m.pick[k];
 const a=d.names[p.a],b=d.names[p.b],c=d.names[p.c];el('title').textContent=a.join(' / ')+'　'+palette[p.gold]+' → 蓝';
 el('guard').textContent='配对保护 '+b[1]+'　第三对象 '+c[1]+'　选定剂量 '+axis[chosen]+' 倍　'+(p.strict?'严格资格':'* 补充材料，未入严格分母');
 const roles=[0,2,4,6,12].map(j=>j+f),labels=[...a,b[1]+'（英）',c[1]+'（英）'],inks=['#1779ae','#039679','#9953b0','#ce6932','#99792f'];
 let curves=roles.map(j=>z.slice(0,7).map(frame=>frame[j][1]-Math.max(...frame[j].filter((_,h)=>h!==1))));
 let top=Math.max(1,Math.ceil(Math.max(...curves.flat()))),low=Math.min(-1,Math.floor(Math.min(...curves.flat()))),x=i=>55+103*i,y=v=>20+212*(top-v)/(top-low);
 let svg='<rect x="'+(x(chosen)-20)+'" y="10" width="40" height="237" fill="#eaf4ef"/>';
 for(let j of [top,0,low])svg+='<path stroke="'+(j?'#dfe9ec':'#82989e')+'" d="M48 '+y(j)+'H690"/><text x="37" y="'+(y(j)+5)+'" text-anchor="end">'+j+'</text>';
 axis.forEach((n,i)=>svg+='<text x="'+x(i)+'" y="267" text-anchor="middle">'+n+'</text>');
 curves.forEach((v,j)=>{svg+='<polyline fill="none" stroke="'+inks[j]+'" stroke-width="2.4" points="'+v.map((h,i)=>x(i)+','+y(h)).join(' ')+'"/>';
 v.forEach((h,i)=>svg+='<circle cx="'+x(i)+'" cy="'+y(h)+'" r="3.8" fill="'+inks[j]+'"><title>'+labels[j]+' '+h.toFixed(3)+'</title></circle>');
 svg+='<circle cx="717" cy="'+(50+40*j)+'" r="5" fill="'+inks[j]+'"/><text x="731" y="'+(55+40*j)+'">'+labels[j]+'</text>'});
 el('plot').innerHTML=svg;
 function table(id,heads,index){
 let out='<tr><th>名称</th>'+heads.map(h=>'<th>'+h+'</th>').join('')+'</tr>';
 for(let j=0;j<9;j++){
 let r=2*j+f;out+='<tr><td>'+['目标','配对','第三'][Math.floor(j/3)]+' · '+[a,b,c][Math.floor(j/3)][j%3]+'</td>';
 for(let i of index){let w=winner[i][r],s=z[i][r].slice().sort((a,b)=>b-a);
 let cls=w===winner[0][r]?'neutral':j<3&&w===1?'cold':'hot';
 out+='<td class="'+cls+(id==='results'&&i===chosen?' chosen':'')+'" title="领先 '+(s[0]-s[1]).toFixed(3)+'">'+palette[w]+'</td>'}
 out+='</tr>'}
 el(id).innerHTML=out}
 table('results',axis,[0,1,2,3,4,5,6]);table('arms',['原始','单教','差异增强','只学真名','真名后教色','只学错名','错名后教色'],[0,7,8,9,10,11,12])
}
for(let k of ['model','object','frame'])el(k).onchange=show;show()
</script></html>"""
if __name__=='__main__':
    check_write(B,15<<20)
    q=read(B/'qualification.json')
    d=dict(names=[v['names']for v in q['items']],dirs=q['dirs'],**{tag:series(tag)for tag in tags})
    (B/'viewer.html').write_text(html.replace('__DATA__',json.dumps(d,ensure_ascii=False,separators=(',',':')).replace('<',chr(92)+'u003c')),'utf8')
