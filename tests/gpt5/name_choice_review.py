"""Recheck the word predictions against the original responses and source tensors."""
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from name_choice_crossfit import OUT,WORK,COLORS,LABELS,UNITS,read,rows,save,file_sha
from fresh_identity_view import render,PAGE


def verify_fits(records):
    fields={k:[] for k in ('suffix','adjacent','genus_head','g','u','a')};ids=[]
    for f in ('0','96','192'):
        with np.load(WORK/f'discovery-{f}-heads.npz') as heads,np.load(WORK/f'discovery-{f}-B39.npz') as mlp:
            ids+=list(heads['ids']);z=heads['z'];fields['suffix'].extend(z[:,2,2]);fields['adjacent'].extend(z[:,2,3]);fields['genus_head'].extend(z[:,1,0])
            for k in ('g','u','a'):fields[k].extend((mlp[k][:,UNITS].astype(np.uint32)*65536).view(np.float32))
    assert ids==[r['case_id'] for r in records]
    words=np.asarray([LABELS.index(r['actual']) for r in records]);y=np.eye(len(LABELS))[words]
    families=np.asarray([r['family'] for r in records]);frames=np.asarray([r['frame'] for r in records])
    count=0
    with threadpool_limits(limits=2):
        for group in sorted(set(families)):
            for fr in (0,1):
                test=np.where((families==group)&(frames==fr))[0];train=np.where((families!=group)&(frames!=fr))[0]
                for m,v in fields.items():
                    X=np.asarray(v,dtype=np.float64)
                    scale=np.maximum(X[train].std(0),1e-5)*np.sqrt(X.shape[1]);X=(X-X[train].mean(0))/scale
                    estimate=Ridge(alpha=1.,solver='cholesky').fit(X[train],y[train]).predict(X[test])
                    assert [LABELS[k] for k in estimate.argmax(1)]==[records[j]['predictions'][m] for j in test]
                    count+=len(test)
    return count


def review():
    s=read(OUT/'conclusion.json');rs=rows(OUT/'case_results.jsonl');qs={r['case_id']:r for r in rows(OUT/'questions.jsonl')};raw={r['case_id']:r for r in rows(WORK/'case_results.jsonl') if r['stage']=='discovery'}
    assert len(rs)==s['n']==len(qs)==len(raw) and all(q['stage']=='discovery' for q in qs.values())
    checked=verify_fits(rs);items=[]
    labels=dict(suffix='B37/H26 名后首位',adjacent='B37/H26 次位',genus_head='B28/H6 属名',a='B39 八单元乘积',lens='B39 MLP 前透镜')
    for r in rs:
        key=r['case_id'];q=qs[key];old=raw[key]
        assert old['output']==r['original_output'] and old['generated_ids']==r['generated_ids']
        ps=[]
        for j,c in enumerate(COLORS):
            for i,v in enumerate((r['pre_mlp_lens'][j],old['color_scores'][j])):
                ps.append([j,i,v,f"{c} · "+('B39 MLP 前残差的 11 色 FP32 透镜' if i==0 else '原模型最终首 token 色组分数')])
        desc='，'.join(label+' 预测 '+r['predictions'][m] for m,label in labels.items())
        msg=f"模型完整作答 {r['original_output']!r}，实物资料 {r['reference']}。{desc}。原题：{q['prompt']}"
        items.append(dict(id=key,name=r['name']+f" · 问法 {r['frame']+1}",aliases=[r['name']],text=msg,points=ps))
    for f in s['frames']:
        local=[r for r in rs if r['frame']==f['frame']]
        for m,stats in f['methods'].items():
            assert stats['hits']==sum(r['predictions'][m]==r['actual'] for r in local)
            groups={r['family']:[x for x in local if x['family']==r['family']] for r in local}
            assert stats['changed_both']==sum(a['actual']!=b['actual'] and a['predictions'][m]==a['actual'] and b['predictions'][m]==b['actual'] for a,b in groups.values())
    render(OUT,items,'新物种的实际答词与各部件的预报',['基本色编号','0=末层 MLP 前，1=原模型输出','首词组分数'])
    html=(OUT/PAGE).read_text('utf8');z=[x[2] for it in items for x in it['points']]
    (OUT/PAGE).write_text(html.replace("cmin:0,cmax:r.source?4:10",f"cmin:{min(z)},cmax:{max(z)}"),encoding='utf8')
    save(OUT/'validation.json',dict(original_questions=len(rs),independent_ridge_predictions=checked,all_method_hit_counts=True,source_sha=file_sha(WORK/'case_results.jsonl')))
    report(s,rs)


def report(s,rs):
    f1,f2=s['frames'];txt=['# 换物名、换问法，还能预报模型实际选的颜色吗？','',
        '对同一批已经作答的植物，重新问一个问题：哪些部件的数值能够预测模型接下来会说哪个颜色，包括它会稳定答错的情况？实物参照只用于评价对错和同属资料基线。它没有进入从头或神经元读出答案的算法。','',
        f"共有 {s['families']} 对属名、98 个物种、{s['n']} 道原题。每一题都用另一种问法、其他 48 对的 96 道题训练。待测对的两个名称和同种加词整体排除。所有材料都曾用于上一阶段的行为观察，这一轮提供回顾性的跨家族预测；独立确认需要另取材料。原封存的 192 题继续保留。",'',
        '每个候选独立拟合一个多分类岭回归。训练集内对各坐标标准化，再按坐标数的平方根缩放。预测为 argmaxₖ [bₖ + Xwₖ]，惩罚系数固定为 1。每个候选的输入取自生成答案之前。表中“实际异答双中”只统计模型对两个物种给出不同词，且算法把两个词都猜对的物名对。该指标能识别总猜默认色所带来的表面成绩。','',
        '|预测使用的信息|问法一准确数 / 98|问法二准确数 / 98|实际异答双中，问法一|实际异答双中，问法二|','|---|---:|---:|---:|---:|']
    names=[('modal','训练问法中最常见的答词'),('spelling','训练集中名字拼写最近的一种植物'),('genus_prior','同属资料的常见花色'),('embedding_value','B0 相同后继 token 的 V'),('genus_head','B28/H6 从属名读出的 128 通道'),('prob','B37/H26 名后首位的注意力概率'),('value','B37/H26 名后首位的 V'),('suffix','B37/H26 名后首位的概率 × V'),('adjacent','B37/H26 名后第二位的概率 × V'),('g','B39 候选八单元的门 G'),('u','同八单元的值 U'),('a','同八单元的 SiLU(G) × U'),('post','B39 MLP 前的完整残差，训练读出'),('lens','B39 MLP 前的完整残差，原参数读出')]
    for m,name in names:
        a,b=f1['methods'][m],f2['methods'][m]
        txt.append(f"|{name}|{a['hits']}|{b['hits']}|{a['changed_both']}/{f1['different']}|{b['changed_both']}/{f2['different']}|")
    txt+=['','## 哪些部件能用来做下一次预报','']
    for f in (f1,f2):
        a=f['gates']['a'];src=f['gates']['suffix'];random=[v['hits'] for k,v in f['methods'].items() if k.startswith('random')]
        txt.append(f"问法 {f['frame']+1} 有 {f['same']} 对实际同答，{f['different']} 对实际异答。B37 首位相对于五个冻结对照中最强者的准确率差为 {min(src['margins'].values()):+.1%}。B39 八单元乘积严格胜过 {a['random_groups_beaten']}/64 组同层随机八单元；随机组准确数中位数 {float(np.median(random)):.1f}/98。")
        txt.append('')
    suffix_hist=Counter(r['predictions']['suffix'] for r in rs)
    actual_hist=Counter(r['actual'] for r in rs)
    txt+=['用 B37 首位通道训练的读出在 196 题上报出的各词及次数为 '+str(dict(suffix_hist))+'。原模型的完整作答为 '+str(dict(actual_hist))+'。同一问法内，配对两端的后继 token 和位置相同。跨问法训练时后继 token 和周围措辞可以改变，训练范围也只有 48 个其他属名对。这一结果限定在冻结的线性读出和这种迁移条件。','',
        f"按两问法合计，末层 MLP 前的原参数透镜猜中 {f1['methods']['lens']['hits']+f2['methods']['lens']['hits']}/{s['n']} 个最终颜色词。两问重复测量相同的 98 个物种，比较和重采样的单位为 49 对。",'']
    txt+=['冻结的门要求在两问法逐题准确率和异答双中均达 60%，还需满足各项基线和随机组对照。通过的路线为 '+('、'.join(s['pass_routes']) or '无')+'。不同分折反复用到相同训练材料，重采样区间用于描述选入的家族。测量来自模型自然计算，准确预测也不能单凭这一分析推出该单元的因果作用。','',
        f"98 个物种中有 {s['stable_wrong_names']} 个在两种问法给出同一错误词。它们是检验“能读出模型的倾向”和“知道实物是什么颜色”的直接对照。"]
    for f in (f1,f2):
        txt+=['',f"在问法 {f['frame']+1} 的这 {f['stable_wrong']} 个稳定错答上，B37 首位预报中 {f['methods']['suffix']['stable_wrong_hits']} 次，B39 八单元乘积预报中 {f['methods']['a']['stable_wrong_hits']} 次，MLP 前原参数透镜预报中 {f['methods']['lens']['stable_wrong_hits']} 次。"]
    ex=[r for r in rs if r['stable_wrong'] and r['frame']==0 and r['predictions']['lens']==r['actual'] and r['predictions']['suffix']!=r['actual']]
    for r in ex[:2]:
        txt+=['',f"{r['name']} 的实物参照为 {r['reference']}，两问都答 {r['actual']}。在第一问，B37 首位预报 {r['predictions']['suffix']}，末层 MLP 前的原参数读出预报 {r['predictions']['lens']}。"]
    qa=s['qa'];txt+=['','## 误差与证据边界','',
        f"原参数透镜只读 11 种基本色的预定首词组，使用末端 RMSNorm 和词表权重；十一色之外的词和后续格式无法由它预测。在最终残差用相同 float32 计算做数值检查，与档案的原生 BF16 首选色组一致 {qa['final_pooled_agreement']}/{s['n']}，组分数最大绝对差 {qa['max_pooled_abs_difference']:.3f}。最终残差仅用于这一检查。"]
    for name,label in [('less_than_one','末层 MLP 前第一和第二色分差小于 1'),('one_or_more','该分差至少为 1')]:
        z=s['post_margin_bins'][name];txt+=['',f"{label} 的 {z['n']} 题，原参数透镜预报中 {z['pre_correct']} 题，B37 首位预报中 {z['suffix_correct']} 题。"]
    txt+=['','B37/H26 只能代表同一名字之后一个位置、一个头在答案处读出的局部贡献。更晚的残差混合了上游许多部件。两者的预测差距可以缩小后续搜索范围，仍不能独自确定中间哪条路径驱动颜色选择。现有无色卡绿灰组的原模型干预范围仍为原先 39 个常见物类。','',
        '下一阶段优先定位最后一次改变首选色的残差更新。在发现材料上事先限定两种问题：末层之前已经偏向最终词的题，错误先验从哪里进入；末层前后首选改变的题，是 B39 写入还是相近分数下的量化误差。后者逐题核对所有竞争颜色的原生读出、全词表实际答案、剂量对照及副作用。在不同物种和新句式上给出可失败的预测，再决定是否做干预。先检索既有 B32 之后的选词和 B39 的 pH、绿灰、红蓝记录。','',
        '[逐题预报与原值 3D]('+PAGE+') · [完整作答和反例](case_results.jsonl)']
    (OUT/'研究结果.md').write_text('\n'.join(txt)+'\n',encoding='utf8')


if __name__=='__main__':review()
