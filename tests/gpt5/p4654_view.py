"""Read-only stand-alone browser file. No server, no client integration."""
from p4654_audit import *
def readcsv(t,k):
    with (B/(t+'_'+k+'.csv')).open(encoding='utf-8-sig')as h:return list(csv.DictReader(h))
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>换一种问法 · P4654</title><style>
body{margin:26px auto;max-width:1100px;padding:0 3%;background:#f2f5f7;color:#153849;font:15px/1.6 "Microsoft YaHei",sans-serif}
h1{margin:.25em 0}h2{font-size:18px;margin:0 0 8px}small{color:#526976}section{background:white;padding:14px 20px;margin:16px 0;border-radius:10px;overflow:auto}select{padding:7px;border:1px solid #a7b8c0;border-radius:5px;margin:0 10px 0 5px;font:inherit}table{width:100%;white-space:nowrap;text-align:right;border-spacing:3px;font-variant-numeric:tabular-nums}td,th{padding:6px 11px;background:#f2f6f8}th{text-align:right}td:first-child,th:first-child{text-align:left}
.yes{color:#075781;background:#dff2fa}.no{color:#984217;background:#ffecde}.guard{color:#186252;background:#e7f7ef}button{padding:6px 12px;border:1px solid #246e7d;background:#fff;color:#24546b;border-radius:5px;font:inherit}
</style><small>P4654　/　同名跨问法　·　两模型离线复算</small><h1>同一个名字，换一种问法</h1>
<p>固定物名。原问以 Object 开头，问尾为 The typical color is。改前缀用 Item，改问尾用 Its usual color is。</p>
<label>模型<select id="model"><option value="qwen">Qwen3-14B</option><option value="glm">GLM-4-9B</option></select></label>
<label>目标<select id="which"></select></label><button id="reverse">反向修改</button>
<section><h2 id="title"></h2><div id="answer"></div><p>各格显示实际加载两步增量后的答案与蓝色领先最强对手的分数。悬停看更新前的答案与分差。蓝底为目标变蓝，橙底为保护对象改答。仅含十一色竞争。</p></section>
<section><h2>同一英文名的因果干预</h2><div id="effect"></div><p>以原问为受体。第一列数字是换题引起的学习增益变化，右侧数字为只换特定投影后测得的增益变化。越接近第一列越好。增益为更新后减更新前的蓝色领先分数。换问尾时物名看不到后文，单独 K 和 V 未测。</p></section>
<section><h2>外接读出能否同时保护两件同色物体？</h2><div id="window"></div>
<p>仅评价两条新组合。区间内强度能让目标六题变蓝并保护另十二题。无穷表示没有正相似度的上界约束。此表借助物名范围和额外调分，不是参数修改结果。补充组未按四问全对筛选。</p></section>
<script>
const d=__DATA__,el=k=>document.getElementById(k),sel=el('which'),model=el('model');
const col={black:'黑',blue:'蓝',brown:'棕',gray:'灰',green:'绿',orange:'橙',pink:'粉',purple:'紫',red:'红',white:'白',yellow:'黄'};
const fixed=x=>x==='inf'?'∞':x===''?'—':Number(x).toFixed(3);
const table=(heads,rows)=>'<table><tr>'+heads.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(x=>x.startsWith('<td')?x:'<td>'+x+'</td>').join('')+'</tr>').join('')+'</table>';
d.items.forEach((s,j)=>sel.add(new Option(s,j)));sel.value=String(d.items.findIndex(x=>x.includes('rice ')));
function show(){
const t=d[model.value],j=+sel.value,rs=t.cells.filter(x=>+x.direction===j),names=['目标','配对','第三'];
el('title').textContent=d.items[j]+'　/　'+rs[0].dose+' 倍　'+(+rs[0].strict?'严格组':'补充组');
let rows=[];for(let i=0;i<9;i++){
 const s=rs.slice(i*4,i*4+4);
 rows.push([names[Math.floor(i/3)]+' · '+s[0].name,...s.map(x=>'<td class="'+(i<3?(x.winner==='blue'?'yes':''):(x.winner!==x.original?'no':''))+'" title="原答 '+col[x.original]+' '+fixed(x.start)+'">'+col[x.winner]+'　'+fixed(x.end)+'</td>')])}
el('answer').innerHTML=table(['名称','原问','换问尾','换前缀','都换'],rows);
el('effect').innerHTML=table(['层段与供体','换题实测','Q','K','V','KV','QKV'],t.reuse.filter(x=>+x.index===j).map(x=>[(x.layer==='8'?'B8–13':'B26–31')+' · '+({prefix:'换前缀',tail:'换问尾',both:'都换'})[x.donor],...['truth','q','k','v','kv','qkv'].map(k=>fixed(x[k]))]));
const keys={h8:'浅层预报',h0:'嵌入预报',mean:'均值',form:'词形',mix:'旧题均值',prefix:'同前缀旧题',tail:'同问尾旧题',constant:'统一强度'};
el('window').innerHTML=table(['成本来源','预测区间','强度','实测区间','单向通过'],t.interval.filter(x=>+x.direction===j).map(x=>[keys[x.method],x.method==='constant'?'—':+x.dose?fixed(x.lo)+' ~ '+fixed(x.hi):'拒绝',fixed(x.dose),Number(x.newLow)<Number(x.newHigh)||x.newHigh==='inf'?fixed(x.newLow)+' ~ '+fixed(x.newHigh):'空集',+x.passNew?'<td class="guard">是</td>':'否']));
}
model.onchange=sel.onchange=show;el('reverse').onclick=()=>{sel.value=String((+sel.value)^1);show()};show()
</script></html>"""
check_write(B,8<<20)
q=read(O53/'qualification.json')
data={t:{k:readcsv(t,k)for k in ['cells','reuse','interval']}for t in tags}
data['items']=[q['items'][o['a']]['names'][0]+' / '+q['items'][o['a']]['names'][1] for o in q['dirs']]
(B/'viewer.html').write_text(page.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',chr(92)+'u003c')),'utf8')
