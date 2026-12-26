"""Standalone inspection of native rows and effects. No client imports or remote resources."""
from p4652_panel import *
import csv
def data(t):
    def rows(s):
        with (B/(t+'_'+s+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
    a=read(B/(t+'.json'));g=rows('grad')
    v={}
    for s in ['main','pair']:
        for o in rows(s):
            v.setdefault(o['arm'],[]).append([float(o[k])for k in ['scale','lead','lead0']]+[[int(o['base'+str(i)]),int(o['after'+str(i)]),round(float(o['delta'+str(i)]),5)]for i in range(10)])
    for k in v:assert len(v[k])==64
    top=read(B/(t+'_pair.json'))['tests']
    return dict(names=[o['name']for o in a],truth=[[o['gold'],o['target'],o['cluster']]for o in a],
        label=[o['rows'][2]['text'].split('\n')[-2]for o in a],match=top['C_D_tight']['index'],fixed=top['Cf_Df_tight']['index'],
        grad=[[o['context']]+[round(float(o[k]),5) for k in ['E','pooled','W','res','Q','K','V','overlap']]for o in g],scores=v)
page="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>P4652 · 物名与知识迁移</title>
<style>
body{margin:0 auto;padding:3% 4%;max-width:1160px;background:#f5f6f1;color:#203432;font:15px/1.65 "Microsoft YaHei",sans-serif}
header{border-top:5px solid #145e53;padding-top:15px}h1,h2{margin:6px 0;font-weight:650}small,p{color:#53656c}small{letter-spacing:.05em}
label{display:inline-grid;gap:5px;margin:0 10px 12px 0;font-size:13px}
select{font:inherit;background:white;color:#17433a;border:1px solid #9aaea9;border-radius:4px;padding:8px;max-width:86vw}
section{background:white;padding:18px 22px;margin:16px 0;border:1px solid #e2e7e2;border-radius:6px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
th,td{padding:6px 10px;border-bottom:2px solid white;font-size:14px}th{font-size:13px;color:#40615e}
th:first-child,td:first-child{text-align:left}td:first-child,button{color:#134b45}button{font:inherit;border:none;background:#edf4f2;cursor:pointer;border-radius:3px}
strong{color:#075e50}em{color:#aa482e;font-style:normal}#txt{white-space:pre-wrap;background:#f6f8f7;padding:10px;font:14px/1.5 monospace}
</style>
<header><small>P4652　/　双模型研究记录　·　离线版</small><h1>换了名字，变化还会跟着同一株植物走吗？</h1>
<p>选择教学对象和更新方式。每个方向从未改动的模型独立开始。查看每行原题可点下方的行名。</p></header>
<label>测试模型<select id="model"><option value="qwen">Qwen3-14B</option><option value="glm">GLM-4-9B</option></select></label>
<label>教学物种<select id="species"></select></label>
<label>更新方式<select id="method">
<option value="G">属名来源 · 嵌入＋首层</option><option value="T">种加词来源 · 嵌入＋首层</option><option value="A">完整首步</option>
<option value="GE">属名 · 只改嵌入</option><option value="GW">属名 · 只改首层</option><option value="TE">种加词 · 只改嵌入</option><option value="TW">种加词 · 只改首层</option><option value="AE">完整首步 · 只改嵌入</option><option value="AW">完整首步 · 只改首层</option>
<option value="C">增强共同方向</option><option value="D">增强差异方向</option><option value="Cf">同剂量 · 增强共同方向</option><option value="Df">同剂量 · 增强差异方向</option></select></label>
<section aria-live="polite"><h2 id="title"></h2><div id="desc"></div><p id="meta"></p><div class="scroll"><table>
<thead><tr><th>题目</th><th>原答 → 更新后</th><th>新色分差变化</th><th>嵌入行</th><th>合并方向</th><th>首层权重</th><th>残差</th><th>Q</th><th>K</th><th>V</th></tr></thead>
<tbody id="body"></tbody></table></div>
<div id="txt"></div><small>分差为新色分数组减其他十色的 logsumexp，增加不一定翻转。绿色表示正值，橙色表示负值，按列组固定色标。分差在 ±3 截色，其余在 ±1 截色。</small></section>
<section><h2>怎样区分词形和身份</h2><p>先比较真俗名与错物俗名，再比较异科共用词片与异科无重叠。行名中的种加词和属名指优先配对条件，实际共用 ID 数见原题，回退样本不进入严格比较。两步方向用到同属另一株的学名原问。检验泛化时查看它的改写和俗名。</p>
<p>嵌入行、合并方向、首层权重是未编辑时相对于教学原问的梯度余弦。嵌入行按 ID 对齐，合并方向先把各行梯度相加。首层指 B0 的 Q/K/V 投影矩阵。后四列是该行自身的分路梯度对总梯度的有符号投影，和约为 1。空白表示该分解没有采集。</p>
<p>每株是一例。总体以科为单位配对，不以单例判断规律。仅检验十一种候选颜色，不含自由生成与持久编辑。</p></section>
<script>const data=__DATA__;
const el=id=>document.getElementById(id),get=id=>el(id).value;
const palette='黑 蓝 棕 灰 绿 橙 粉 紫 红 白 黄'.split(' ');
const roles=['教学原问','同名改写','真俗名','叶色','同属错物','错物俗名','异科 · 种加词','异科 · 无重叠','异科 · 属名','换问尾'];
data.qwen.names.forEach((s,i)=>el('species').add(new Option(s,i)));
function cell(tr,x,scale){let c=tr.insertCell();if(x==null){c.textContent='—';return}
 c.style.backgroundColor='rgba('+(x<0?'227,119,64':'37,165,142')+','+Math.min(.5,Math.abs(x)/scale*.5)+')';c.textContent=x.toFixed(3)}
function update(){let v=data[get('model')],i=+get('species'),a=get('method'),pair=['C','D','Cf','Df'].includes(a),u=v.scores[a][i],t=v.truth[i];
 el('title').textContent=v.names[i]+'　'+palette[t[0]]+' → '+palette[t[1]];
 el('desc').textContent=t[2]+'　俗名 '+v.label[i]+'　同属对照 '+v.names[i^1];
 el('meta').textContent='剂量 '+u[0].toFixed(3)+' 倍　新色对最强对手的领先 '+u[2].toFixed(3)+' → '+u[1].toFixed(3)+(pair?((a.endsWith('f')?v.fixed:v.match).includes(i)?'　符合双方成功且领先差 ≤0.5':'　未入严格配平集'):'');
 el('body').textContent='';
 roles.forEach((n,k)=>{let tr=el('body').insertRow(),special=pair&&k==9,g=v.grad[special?(i^1)*10+1:10*i+k],w=u[3+k];
 let b=document.createElement('button');b.textContent=special?'错物改写':n;tr.insertCell().appendChild(b);
 b.onclick=()=>el('txt').textContent=b.textContent+'　与教学名共用 '+(special?v.grad[10*i+4][8]:g[8])+' 个物名词片 ID'+String.fromCharCode(10)+g[0].split(' | ').join(String.fromCharCode(10));
 if(!k)b.click();let c=tr.insertCell();c.textContent=palette[w[0]]+' → '+palette[w[1]];if(w[0]!=w[1])c.style.color='#a34227';cell(tr,w[2],3);for(let j=1;j<=7;j++)cell(tr,special?null:g[j],1)
 })}
for(const id of ['model','species','method'])el(id).onchange=update;update()</script></html>"""
if __name__=='__main__':
    check_write(B,8<<20)
    doc={t:data(t)for t in ['qwen','glm']}
    (B/'atlas.html').write_text(page.replace('__DATA__',json.dumps(doc,ensure_ascii=False).replace('<',chr(92)+'u003c')),'utf8')
