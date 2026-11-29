"""Verify raw BF16 top tokens, spelling groups and all saved signed writes; build local replay."""
import base64
import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from flower_native_choice_endpoint import OUT,WORK,PRIOR,ROOT,COLORS,read,rows,save,file_sha,normalized
from fresh_identity_view import render,PAGE


def verify():
    summary=read(OUT/'conclusion.json');rr=rows(OUT/'case_results.jsonl')
    qs={r['case_id']:r for r in rows(OUT/'questions.jsonl')}
    old={r['case_id']:r for r in rows(PRIOR/'case_results.jsonl')}
    choices=read(WORK/'protocol.json')['analysis']['selection']['choices'];max_pool=0.;seen=[]
    with np.load(OUT/'all-unit-writes.npz') as f:
        assert f['ids'].tolist()==[r['case_id'] for r in rr] and np.array_equal(f['indices'],np.arange(17408))
        units=f['values']
    for name in summary['files']:
        with np.load(OUT/name) as f:
            ids=f['ids'].tolist();start=len(seen);seen+=ids
            x,y=[(f[k].astype(np.uint32)<<16).view(np.float32) for k in ('before','after')]
        assert x.shape==y.shape==(len(ids),151936)
        for j,key in enumerate(ids):
            r=rr[start+j];u=units[start+j]
            assert key==r['case_id'] and r['source_batch']==name and r['row']==j
            assert r['generated_ids']==old[key]['generated_ids'] and r['output']==old[key]['original_output']
            for li,(v,k,rank,ties) in enumerate([(x[j],'first','runner_before','ties_before'),(y[j],'last','runner_after','ties_after')]):
                assert v.argmax()==r[k] and np.count_nonzero(v==v.max())==r[ties]
                clone=v.copy();clone[r[k]]=-np.inf;assert clone.argmax()==r[rank]
                pooled=np.asarray([logsumexp(v[a].astype(float)) for a in choices])
                e=float(np.abs(pooled-r['colour_scores'][li]).max());assert e<1e-5;max_pool=max(max_pool,e)
                # The native reduction may round spelling-group near-ties identically.
                assert COLORS[np.argmax(r['colour_scores'][li])]==r['native_modes'][li]
            assert r['before']==float(x[j,r['last']]-x[j,r['other']]) and r['after']==float(y[j,r['last']]-y[j,r['other']])
            assert abs(u.sum(dtype=np.float64)-r['unit_sum'])<.0001
            pos=np.sort(u[u>0].astype(np.float64))[::-1]
            assert r['k50']==int(np.searchsorted(pos.cumsum(),pos.sum()/2)+1)
            assert r['k90']==int(np.searchsorted(pos.cumsum(),pos.sum()*.9)+1)
            clos=r['after']-r['before']-r['unit_sum']-r['rescale']-r['residual_round']-r['readout_round']
            assert abs(clos-r['closure'])<1e-8
    assert set(seen)==qs.keys()==old.keys() and len(seen)==len(rr)==196
    assert sum(r['old_pre_miss'] for r in rr)==10 and sum(r['old_final_disagreement'] for r in rr)==3
    save(OUT/'validation.json',dict(whole_vocab_logits_checked=2*len(rr)*151936,cases=len(rr),unit_coordinates_checked=int(units.size),
        max_independent_spelling_difference=max_pool,questions_sha=file_sha(OUT/'questions.jsonl'),prior_disagreements=[r['case_id'] for r in rr if r['old_pre_miss'] or r['old_final_disagreement']]))
    return summary,rr,qs,units


def make_view(s,rs,qs,units):
    items=[];m={True:'通过',False:'未过'}
    for i,r in enumerate(rs):
        values=r['colour_scores'];ps=[[j,b,v[j],f"{COLORS[j]} · "+('末层 MLP 前' if b==0 else '末层 MLP 后')] for b,v in enumerate(values) for j in range(len(COLORS))]
        txt=f"原生首词 {r['token_text'][0]!r} → {r['token_text'][1]!r}。完整回答 {r['output']!r}，实物花色 {r['reference']}。两端最高分并列数 {r['ties_before']}、{r['ties_after']}。"
        txt+=f"单元分值对应 {r['token_text'][1]!r} 减 {r['token_text'][2]!r}；数值分账{m[r['ledger_pass']]}。"
        if not s['audit']:txt+='总体原生复核未过，以下数值限于排查。'
        items.append(dict(id=r['case_id'],name=r['name']+f" · 问法 {r['frame']+1}",aliases=[r['name']],points=ps,
            array=base64.b64encode(units[i].astype('<f4',copy=False).tobytes()).decode('ascii'),
            text=txt+' 原题：'+qs[r['case_id']]['prompt']))
    render(OUT,items,'真实花色原题：首词竞争和末层单元写入',['基本色编号','0=MLP 前，1=MLP 后','原生首词组分数'])
    page=OUT/PAGE;html=page.read_text('utf8')
    controls='<label>原值 <select id="metric"><option value="points">前后色词分数</option><option value="units">B39 全部 17,408 单元</option></select></label> <label id="picker" hidden>单元 <input id="unit" type="number" min="0" max="17407" step="1" value="0"></label>'
    html=html.replace('<p id="description">',controls+'<p id="description">')
    js="""
function unitValues(r){
  const bytes=Uint8Array.from(atob(r.array),c=>c.charCodeAt(0));
  return new Float32Array(bytes.buffer);
}
function showUnit(){
  const ix=el('unit').valueAsNumber;
  const i=select.selectedIndex<0?-1:Number(select.value);
  if(i<0||!Number.isInteger(ix)||ix<0||ix>17407){el('raw').textContent='无';return;}
  const values=unitValues(d.items[i]);el('raw').textContent=JSON.stringify([ix%128,Math.floor(ix/128),values[ix],'B39/U'+ix]);
}
"""
    html=html.replace('function populate()',js+'\nfunction populate()')
    html=html.replace("const ps=r.points;", """const isUnits=el('metric').value==='units';el('picker').hidden=!isUnits;
 const ps=isUnits?Array.from(unitValues(r),(v,i)=>[i%128,Math.floor(i/128),v,'B39/U'+i]):r.points;
 const axes=isUnits?['单元编号余数（除以 128）','单元编号商（除以 128）','带符号写入（logit）']:d.axes;""")
    low=min(x[2] for it in items for x in it['points']);high=max(x[2] for it in items for x in it['points']);lim=float(np.abs(units).max())
    html=html.replace("title:d.axes[","title:axes[").replace("cmin:0,cmax:r.source?4:10",f"cmin:isUnits?{-lim}:{low},cmax:isUnits?{lim}:{high}").replace("size:4,color:","size:isUnits?2:4,color:")
    html=html.replace("el('search').oninput=populate;", "el('metric').onchange=draw;el('unit').oninput=showUnit;el('search').oninput=populate;")
    html=html.replace("fig.dataset.ready=r?.id||'empty';return","el('picker').hidden=true;fig.dataset.ready=r?.id||'empty';return")
    page.write_text(html,'utf8')
    ex=next((r for r in rs if r['category']=='different_colour' and r['unique_endpoints']),rs[0]);i=rs.index(ex)
    check=read(OUT/'view-check.json');check.update(id=ex['case_id'],raw=items[i]['points'][0],modes=dict(units=[0,0,float(units[i,0]),'B39/U0']),
        last_unit=[17407%128,17407//128,float(units[i,-1]),'B39/U17407'])
    save(OUT/'view-check.json',check)


def report(s,rs):
    a=s['all'];checks=s['checks'];total=s['n'];lines=['# 最后一层 MLP 在哪些花色题上真的改变了首词？','',
        f"本轮复用 Qwen3-14B 原生 BF16 的 {total} 道已作答原题，涉及 98 个植物物种、49 对属名、两种问法。把答案位置在末层 MLP 前后的两条残差分别送入原模型最后的归一化和完整的 151,936 词表，记录分数最高的原生 token、并列情况和实际竞争者。MLP 前的读数是对中间状态作一次输出读出。完整生成沿用档案里的原回答。",'',
        f"在原设备、批大小 8、下投影长度 80 上逐题复算。最终首词 ID 与原生成精确一致 {checks['token_ok']}/{total}，全部 11 个词组的分数通过 10⁻⁶ 容差 {checks['group_ok']}/{total}，最大绝对差 {s['max_group_error']:.7g}。SiLU(G)×U 与归档 A 逐坐标一致 {checks['a_ok']}/{total}，用原始下投影和残差加法恢复最终向量逐位一致 {checks['y_ok']}/{total}。整体数值门"+('通过。' if s['audit'] else '未过，后续数字仅供排查。'),'',
        '|题目范围|题数|原生首 token 未改|换成另一基本色|其中两端均唯一最高|同色换拼写|涉及色词以外 token|11 色词组首选改变|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,name in [('all','全部'),('old_misses','此前 11 色 FP32 预报与作答不一致'),('precision','此前最终残差精度对照不一致'),('weak','此前首、次色分差小于 1'),('strong','此前首、次色分差至少 1')]:
        x=s[k];c=x['categories'];lines.append(f"|{name}|{x['n']}|{c.get('unchanged',0)}|{c.get('different_colour',0)}|{x['different_unique']}|{c.get('same_colour_spelling',0)}|{c.get('other_token',0)}|{x['group_switch']}|")
    changes=[r for r in rs if r['category']=='different_colour']
    truth=Counter((normalized(r['token_text'][0])==r['reference'],r['word']==r['reference']) for r in changes)
    lines+=['',f"与原记录的实物花色比对，{len(changes)} 题换色中有 {truth[False,True]} 题从错转对，{truth[True,False]} 题从对转错，{truth[False,False]} 题换成了另一个错误色。这是把末层前读出与最终回答同参照对照的描述性计数。"]
    lines+=['',f"先前 10 个弱分差错配与 3 个最终精度差异有 {s['overlap']} 题重合。全量题目在末层之前有 {a['ties_before']} 题最高分并列，末层之后有 {a['ties_after']} 题并列。并列时原模型 argmax 取最小 token ID。词组把若干拼写的指数分数相加，所以词组首选也可能与全词表首词不同。",'','## 哪些改选得到明确的分差支持','',
        '|物种和问法|完整输出 / 实物|全词表前 → 后首 token|两端最高分并列数|新词减旧词分差（前 → 后）|正写入达到一半的单元数|','|---|---|---|---|---:|---:|']
    for r in rs:
        if r['category']=='unchanged' and not (r['old_pre_miss'] or r['old_final_disagreement']):continue
        lines.append(f"|{r['name']} · {r['frame']+1}|{r['word']} / {r['reference']}|{r['token_text'][0]!r} → {r['token_text'][1]!r}|{r['ties_before']}、{r['ties_after']}|{r['before']:+.3f} → {r['after']:+.3f}|{r['k50'] if r['ledger_pass'] else '分账超差'}|")
    lines+=['','表内同一首词保持时，分差取胜者减去初始第二名。改词时取最终胜者减去原胜者。即使两个首词都属于颜色，也要检查它们是否指不同基本色。','',
        '## 全部 MLP 单元的带符号写入','',
        '令 x、y 分别为末层 MLP 前、后的答案位置残差，r 为包括 ε 的均方根，q 为两个竞争 token 的输出权重之差乘以归一化权重。第 i 个单元写入的分差为 Aᵢ × (q·Wdown[:,i])/rᵧ，其中 Aᵢ = SiLU(Gᵢ) × Uᵢ。把这些项相加，另记整个 x 从 1/rₓ 变为 1/rᵧ 所引入的变化、原生下投影和加法的舍入差、最终归一化及词表读出的舍入差，就能核对实际分差的改变。分账固定在实际出现的两个词上。','',
        f"{s['ledger_valid']}/{total} 道题通过分账校验。全单元和与原生残差更新投影的最大差为 {s['max_unit_round']:.5f} logit。另记舍入和尺度后，实际前后分差变化的最大闭合误差为 {s['max_closure']:.2g} logit。",'',
        '对每题的所有正写入从大到小排序，K50 表示累加到全部正写入之半需要多少个单元。负写入另外保存。K50 反映该次投影的集中程度，不能给出改变答案所需的最少单元数。']
    for g in s['groups']:
        lines+=['',f"问法 {g['frame']+1} 中，两端均唯一、确实换了基本色且分账合格的有 {g['eligible']} 题，来自 {g['families']} 对属名。K50 中位数为 "+('无。' if g['median_k50'] is None else f"{g['median_k50']:.1f}。")]
    for target in [(False,True),(True,False)]:
        ex=next((r for r in changes if r['unique_endpoints'] and r['ledger_pass'] and (normalized(r['token_text'][0])==r['reference'],r['word']==r['reference'])==target),None)
        if ex:
            lines+=['',f"以 {ex['name']} 第 {ex['frame']+1} 问为例。参照 {ex['reference']}，首词 {ex['token_text'][0]} → {ex['token_text'][1]}。支持新词的单元共写入 {ex['positive']:+.3f} logit，反向单元合计 {ex['negative']:+.3f}，两者相抵后为 {ex['unit_sum']:+.3f}。最强八个正写入仅占正总量的 {ex['top8_share']:.1%}，达到一半用到 {ex['k50']} 个。前三个正写入的 B39 单元编号为 {', '.join(str(v) for v in ex['top8'][:3])}。"]
    verdict={'underpowered':'两问法未同时具备至少八对独立属名，当前材料不足以判断跨物种改词普遍由少数还是很多单元负责。','concentrated':'在冻结的描述口径下，两问法都满足正写入集中门。','dispersed':'在冻结的描述口径下，两问法都满足正写入分散门。','mixed':'两问法没有共同满足集中或分散的冻结判据。','numerical gate failed':'整体重放数值门未通过，分账不足以支持机制结论。'}[s['concentration']]
    lines+=['',verdict,'',
        '模型会在最后一个 MLP 之前形成答案偏好，剩下的接近项中才有机会观察它是否改词。该端点复核只回答最后一步发生了什么。196 题均已曝光，192 道保留题仍封存，未对任何单元实施因果干预。旧的无色卡绿灰整组干预仍只覆盖 39 个常见物类。','',
        '下一阶段把“最终稳定答错但早已领先”和“最后确有严格改选”分开。前者应复用已有跨层原场，先定位相同词对何时开始持续领先，再在新物种、新问法预测出现该偏好的层和词。后者只有在新资料中积累足够独立家族，且能从可见前缀预报改选时，才检验原位阻断、实际剂量匹配和恢复。实物参照、完整模型作答和中间读出继续分别保存。','',
        '[逐题 3D 与全 17,408 个单元]('+PAGE+') · [全量原题结果与反例](case_results.jsonl)']
    (OUT/'研究结果.md').write_text('\n'.join(lines)+'\n','utf8')


if __name__=='__main__':
    s,rs,qs,u=verify();make_view(s,rs,qs,u);report(s,rs)
