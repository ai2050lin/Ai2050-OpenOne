"""Check native fields, publish per-case replay, and relate the results to prior evidence."""
from pathlib import Path
from collections import Counter
import sys
import numpy as np
from fresh_suffix_pairs import ROOT,D,HEADS,COLORS,read,rows,save,evaluate,file_sha
from fresh_identity_view import render,PAGE

UNITS=[6914,5605,16269,14121,13834,8578,16400,578]
REGIONS=['属名','种加词','名字后第一个 token','名字后第二个 token']


def review(work):
    summary=read(work/'conclusion.json')
    assert summary['state']=='completed'
    qs={q['case_id']:q for q in rows(D/'questions.jsonl')}
    results=rows(work/'case_results.jsonl')
    by={r['case_id']:r for r in results}
    assert len(qs)==len(results)==len(by) and qs.keys()==by.keys()
    from transformers import AutoTokenizer
    from fresh_suffix_pairs import B
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True)
    traces={};worst=0.;checked=0;n_channels=0;max_head=0.;max_mlp=0.
    for path in sorted(work.glob('*-heads.npz')):
        with np.load(path,allow_pickle=False) as h,np.load(work/path.name.replace('-heads','-B39'),allow_pickle=False) as b:
            ids=h['ids'].tolist();assert ids==b['ids'].tolist()
            mass,z,val,W,grad=(h[k] for k in ('mass','z','v','o','gradient'))
            post_diff=z[:,:,2:]-val*mass[:,:,2:,None]
            assert np.abs(post_diff).max()<.00001 and np.all((mass>=0)&(mass<=1.00001))
            worst=max(worst,float(np.abs(post_diff).max()))
            acts={k:(b[k][:,UNITS].astype(np.uint32)<<16).view(np.float32) for k in ('g','u','a')}
            assert b['g'].shape==b['a'].shape==b['u'].shape and b['g'].shape[1]==17408
            for i,key in enumerate(ids):
                q=qs[key];r=by[key];other=i^1;mate=qs[ids[other]]
                assert q['regions']==mate['regions'] and len(q['input_ids'])==len(mate['input_ids'])
                assert all(j in q['regions'][0] or x==y for j,(x,y) in enumerate(zip(q['input_ids'],mate['input_ids'])))
                assert r['first_token_id']==r['generated_ids'][0] and list(tok(q['actual_input'],add_special_tokens=False).input_ids)==q['input_ids']
                assert tok.decode(r['generated_ids'][:-1] if r['eos'] else r['generated_ids'],skip_special_tokens=False)==r['output']
                for hi,j in [(1,0),(2,2),(2,3)]:
                    dz=z[other,hi,j]-z[i,hi,j] if j==0 else mass[i,hi,j]*(val[other,hi,j-2]-val[i,hi,j-2])
                    delta=W[hi].astype(np.float64)@dz.astype(np.float64)
                    assert np.isclose(np.linalg.norm(delta),r['projections'][str(j)]['dose'],atol=1.e-4,rtol=5.e-5)
                    if r['kind']=='different':assert np.isclose(grad[i].astype(np.float64)@delta,r['projections'][str(j)]['linear_donor_margin'],atol=4.e-5,rtol=5.e-5)
                    checked+=1
                # Every source keeps its native channel order. One item has four switchable views.
                def head_plot(hi,j):
                    pos=q['regions'][j]
                    label=f"B{HEADS[hi][0]}/H{HEADS[hi][1]} · {REGIONS[j]} · token {pos} · p={mass[i,hi,j]:.6g}"
                    return [[u,HEADS[hi][0],float(x),label] for u,x in enumerate(z[i,hi,j])]
                head=head_plot(2,2);direct=head_plot(1,0);adjacent=head_plot(2,3)
                mlp=[[u,n,float(acts[k][i,j]),f'B39 单元 {u} · {k.upper()}'] for j,u in enumerate(UNITS) for n,k in enumerate(('g','u','a'))]
                max_head=max(max_head,max(abs(p[2]) for ps in [head,direct,adjacent] for p in ps));max_mlp=max(max_mlp,max(abs(p[2]) for p in mlp))
                traces[key]=dict(points=head,direct=direct,adjacent=adjacent,mlp=mlp);n_channels+=3*4*128
    assert len(traces)==summary['measured'] and all((k in traces)==('missing' not in r) for k,r in by.items())
    items=[]
    for key,q in qs.items():
        r=by[key];src='，'.join(k+' '+str(v) for k,v in q['refs'].items() if v)
        detail=r.get('missing') or f"完整作答 {r['output']!r}，参照 {r['expected']}。只换属名的另一物种 {r['donor']}。"
        tokens='，'.join(f"{j}={tok.decode([q['input_ids'][j]])!r}" for region in q['regions'] for j in region)
        items.append(dict(id=key,aliases=[q['noun']],name=q['noun']+f" · 问法 {q['frame']+1} · "+q['stage'],
            text=f"{detail} {src}。{tokens}。原题：{q['prompt']}",**traces.get(key,dict(points=[]))))
    render(work,items,'物种花色、注意力来源和末层原值',['原生通道','层','概率加权的 V'])
    page=work/PAGE;html=page.read_text('utf8')
    old="const ps=r.points;"
    assert html.count(old)==1
    html=html.replace('<p id="description">','<label>原场 <select id="metric"><option value="points">B37/H26 名后首位</option><option value="adjacent">B37/H26 名后次位</option><option value="direct">B28/H6 属名</option><option value="mlp">B39 八单元 G/U/A</option></select></label><p id="description">').replace(old,
        "const metric=el('metric').value,ps=r[metric],isMlp=metric==='mlp',axes=isMlp?['MLP 单元','0=G，1=U，2=A','原值']:d.axes;")
    html=html.replace("title:d.axes[","title:axes[").replace("cmin:0,cmax:r.source?4:10","cmin:-(isMlp?%s:%s),cmax:(isMlp?%s:%s)"%(max_mlp,max_head,max_mlp,max_head)).replace("无 · 没有较有把握的肯定色标","无 · 未开封，缺测原因见上方").replace("el('search').oninput=populate;","el('metric').onchange=draw;el('search').oninput=populate;")
    page.write_text(html,encoding='utf8')
    check=read(work/'view-check.json')
    example=traces[check['id']]
    check.update(modes={k:example[k][0] for k in ('direct','adjacent','mlp')},unopened=next((r['case_id'] for r in results if 'missing' in r),None))
    save(work/'view-check.json',check)
    for st,g in summary['gates'].items():assert evaluate([r for r in results if r['stage']==st])==g
    save(work/'validation.json',dict(cases=len(traces),aligned=len(traces),missing=len(results)-len(traces),source_channels=n_channels,
        recomputed_o_projections=checked,max_pv_residual=worst,b39_width=17408,case_hash=file_sha(work/'case_results.jsonl')))
    report(work,summary,results)


def report(w,s,rr):
    frames=s['gates']['discovery']['frames'];audit=read(w/'material.json')['audit']
    lines=['# 真实物品的颜色与 Qwen3-14B 的选词电路','',
        '## 实物、类别和模型预测','','若桌上放着一根香蕉，只把 banana 这个词给模型，它可以知道这一类东西常见什么颜色。它没有看到桌上的这一根。项目归档里有两张照片，同一道 banana 原题都偏向 yellow，一张照片明确标有黄色，另一张明确排除黄色并标为绿色。想解释这两个答案，需要分别测量实物、名称透露的信息和模型的选词。','',
        '|实物参照|检验结果|可推广的范围|','|---|---|---|',
        '|植物|119,522 种有花色记录，7,651 种有至少两份来源一致。在 1,569 个一致的留出物种上，按同属猜花色命中 69.47%，统一猜常见色为 38.56%。|属能提供典型色线索。资料可能引用同一观察，不同物种也会同色。|',
        '|照片|957,685 个带色实例中，760,742 个可定位到 4,312 个词义。在 150,372 个留出实例上，同类照片频率得 48.40%，Qwen 只看名字得 34.89%，统一猜色得 27.89%。|份额用于多色实例。照片条数和不同物类数分别统计。|',
        '|商品、作物与标准色卡|6,674 个单色商品中，事后按商品类型挑最有利的一色也只中 38.85%。923 条有品系历史的成熟果色记录中，加入同品系往年成熟色，命中从 777 条增至 873 条。76 种留出色卡上，按反射谱、照明和观察者计算后预测 2,320 条英语命名，命中 67.69%。|部位、状态、具体配色、照明与人的命名习惯决定可以预测到什么程度。|','',
        '## 已定位的计算环节','','在无色卡、只给常见物名的原题中，最后一层 B39 的绿、灰单元组各有 32 个成员，共有 12 个。抑制绿组或灰组，比等剂量旋转更能降低相应色词的分数；39 个物类的 78 道原题均能原生恢复。共享成员有 5556、6931、11620。绿组成员有 166、2353、2438，灰组成员有 1911、2369、2577。证据针对整组。hill 的第二问由 green 变为 brown；gravel 受扰后首词变成冒号，说明干预也可能影响格式。','',
        '单元写入可由 wᵢ × SiLU(Gᵢ) × Uᵢ 复算。wᵢ 是下投影的第 i 列。自然运行时读这 52 个不同单元，在两种问法中预测绿灰偏好仅分别超过 68/128、88/128 组同层随机单元，均未通过 122/128 门槛。B29/H14 的物名来源有读出线索，至 B39 的稳定因果边待定。两条真实历史档案竞争时，B28/H21 有选源干预证据；人工色卡另有 B26/H36。它们的题目和输入条件不同。','',
        '## 本轮实测','','两份或更多资料记载相同基本花色。每对植物只换属名，种加词、后续 token 和长度相同。发现组和保留组分别使用不同的问法、属与种加词；独立计数单位为不重复的属名对，未按植物科隔离。资料来源间可能重合。两组各有 32 对异色，按事前预估的 35 个百分点效应，配对功效为 0.879；较小效应的功效不足。另有同色对照。未从自然物种总体随机抽样。','',
        f"冻结 {s['prepared']} 道题，本地 BF16 CUDA 实测 {s['measured']} 道，保留 {s['unopened']} 道。完整生成到 EOS 或冻结的长度上限。表示准确率时按每个物种在该问法的一次完整回答记分。输出分差使用各种颜色词首 token 拼法合并后的分数。",'',
        '|问法|异色参照中答对|两个都答对|两个正确色均胜对侧|同色参照给相同答案|同色且两者均正确|',
        '|---|---:|---:|---:|---:|---:|']
    for f in frames:lines.append(f"|{f['frame']+1}|{f['correct']}/{2*f['n']}|{f['both']}/{f['n']}|{f['both_margins']}/{f['n']}|{f['same_answer']}/{f['same_n']}|{f['same_both_correct']}/{f['same_n']}|")
    lines+=['','对同一个后继位置，z=pV。把另一物名的 V 放入本题的 p，得到线性预报 ΔF ≈ ∇F·Wₒ p(V供−V本)。F 是供体参照色减去本题参照色的首词分差；梯度在最终残差计算。这里省略中间块和残差旁路，分数表示末端局部近似。实际前向始终采用原模型。下表分母是有方向的替换，每对计两次，不能当作两份独立证据。','',
        '|问法|B0 相同 token 的 V 完全相同|B37 首位 V 变化大于 B0|首位预报供体色上升|相邻次位对照也预报上升|','|---|---:|---:|---:|---:|']
    for f in frames:
        n=f['n']*2;lines.append(f"|{f['frame']+1}|{f['b0_equal']}/{n}|{f['b37_changed']}/{n}|{f['positive_suffix']}/{n}|{f['positive_adjacent']}/{n}|")
    lines+=['','预注册的正确率要求为 70%，每对都答对的比例要求为 60%，并且要在两问法超过总体颜色、同属、同种加词及相似拼写四个基线。下列准确率在同组异色题按同一口径直接比较。','',
        '|问法|Qwen|统一常见色|同属|同种加词|相似拼写|相对四基线最低增益的家族重采样下界|','|---|---:|---:|---:|---:|---:|---:|']
    for f in frames:
        acc=f['correct']/(2*f['n']);b=f['baseline_advantage']
        lines.append('|'+str(f['frame']+1)+'|'+ '|'.join(f'{v:.1%}' for v in [acc,*[acc-b[k] for k in ('global_mode','genus','epithet','spelling')],f['simultaneous_lo']])+'|')
    measured=[r for r in rr if 'word' in r];lookup={r['case_id']:r for r in measured}
    pair_examples=[]
    for r in measured:
        if r['kind']!='different' or r['frame']!=0:continue
        mate=lookup[r['case_id'].rsplit('/',1)[0]+'/'+r['donor']]
        if r['word']==mate['word'] and not r['correct'] and r['noun']<mate['noun']:
            pair_examples.append((r,mate))
    for a,b in pair_examples[:2]:
        lines+=['',f"反例：{a['noun']} 的参照为 {a['expected']}，{b['noun']} 为 {b['expected']}。第一问均答 {a['word']}，B37/H26 名后首位的 128 维 V 距离为 {a['v_distance'][2]:.3f}。"]
    if s['unopened']:
        lines+=['','发现组行为门未通过，保留组封存。未执行逐边阻断、原生恢复或物种级因果推断。B39 已保存全层 G、U 和乘积；回放的八个单元沿用旧属名研究，属于观察。']
    lines+=['',f"逐项检查先前 4,312 个照片词义，保留旧名排除、清楚的上位类和跨图像稳定性，仅去掉第二个同义名称要求，合格词义 {audit['photo_eligible_senses']} 个。此结论限于这个旧档案、曝光排除和门槛。",'',
       '## 科学判断与下一步','','现实侧可估计给定物类、部位、状态和观察条件的颜色分布。模型侧可计算名称和上下文怎样改变颜色词的竞争。发现同一个词元在后层带有物名信息，是连接两者的一个候选位置；把它解读成“模型已经算出正确花色”，需要它能预报新物种且优于同属常见色。现有证据支持画局部选词图，整个物品身份到正确色词的通用电路仍未闭合。','',
       '后续优先研究模型为何在不同实物上稳定给出相同错误色。先在已有原场上登记一个独立的模型选词问题，用目标色和错误常见色竞争的预报，与“不管名字总说白色或黄色”比较。能在全新物类、问法上预报正确和错误，并通过冻结的门槛，再对单个来源的 V、其注意力和 B39 G/U 做等实际残差剂量干预与原生恢复。实物正确率保留独立评分。','',
       '[逐题 3D 与八单元原值]('+PAGE+') · [原题输出、反例与封存原因](case_results.jsonl)']
    (w/'研究结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':review(Path(sys.argv[1]).resolve(strict=True))
