"""Verify all held-out predictions and expose both target readouts in native 3D replay."""
from collections import Counter,defaultdict
import json
import re
import shutil
import numpy as np
from real_object_color_material import COLORS
from unaided_dual_target import OUT,TEST,TRAIN,read,lines,save,file_sha
from unaided_colour_reference_forms import FORMS
from unaided_dual_target_score import MAIN,BASE,FIELDS,sign_tail,power
PAGE='物品原值-3D.html'

def audit(rows,s,fs):
    sealed=read(OUT/'predictions-before-scoring.json');val=read(OUT/'validation.json')
    assert file_sha(OUT/'predictions-before-scoring.json')==val['sealed_predictions_sha256']
    counts=[0]*4;form=defaultdict(list);invalid=Counter()
    for r in rows:
        assert r['prediction']==sealed[r['case_id']]
        pred=r['prediction']['same'][MAIN];h,a=[COLORS[v.index(max(v))] for v in pred]
        counts[0]+=h==r['reference'];counts[1]+=a==r['reference']
        if r['format_ok']:
            counts[2]+=h==r['hue'];counts[3]+=a==r['hue']
            if r['reference']!=r['hue']:form[r['family']].append(r)
        else:
            raw=r['output'].strip().casefold()
            if not r['eos']:reason='truncated'
            elif r['output_language'] is not None and r['output_language']!=r['language']:reason='other_language'
            elif raw in {'silver','灰褐色','grayish pink'}:reason='fine_or_compound'
            elif raw=='wooden':reason='material_only'
            else:reason='unresolved_or_multiple'
            invalid[reason]+=1
    assert counts==s['overall']['same'][MAIN]['hits']
    for f in fs:
        g=form[f['family']]
        totals={}
        for feature in (MAIN,*BASE):
            ds=[]
            for r in g:
                pred=np.asarray(r['prediction']['same'][feature]);i=COLORS.index(r['reference']);j=COLORS.index(r['hue'])
                ds.append(.5*(pred[0,i]-pred[0,j]-pred[1,i]+pred[1,j]))
            totals[feature]=sum(ds)/len(ds)
        assert abs(f['gain']-(totals[MAIN]-max(totals[k] for k in BASE)))<1e-10
    assert sum(invalid.values())==len(rows)-s['valid'] and len(form)==len(fs)
    check=read(OUT/'form-design.json');assert check['responses']==0 and not check['distributed']
    for file in FORMS:
        text=(OUT/file).read_text('utf8');g=check['forms'][file]
        assert len({r['item'] for r in g})==4 and all(r['name'] in text for r in g)
        assert not re.search(r'\b('+'|'.join(COLORS+['grey','model','expected'])+r')\b',text,re.I)
    assert all(len({check['forms'][f][i]['item'] for f in FORMS})==4 for i in range(4))
    val.update(outcome_counts_recomputed=counts,disagreement_families_recomputed=len(form),invalid=dict(invalid),
               participant_forms_checked=len(FORMS),responses=0,per_field_vectors=sum(len(r['prediction'][a])*2 for r in rows for a in ('same','cross')))
    save(OUT/'validation.json',val)

def view(rows):
    info={}
    for r in rows:
        fields={}
        for field in FIELDS:
            labels=[]
            for p in range(4):
                key=f'{field}/{p}';targets=[COLORS[int(np.argmax(v))] for v in r['prediction']['same'][key]]
                labels.append(f'预测人类典型色 {targets[0]}　预测模型答色 {targets[1]}')
            fields[field]=labels
        info[r['case_id']]=fields
    html=(TEST/PAGE).read_text('utf8');anchor='const data='
    assert html.count(anchor)==1
    html=html.replace(anchor,'const dualTarget='+json.dumps(info,ensure_ascii=False,separators=(',',':'))+';\n'+anchor)
    point="'token 位置 '+r.pos[p]"
    assert point in html
    html=html.replace(point,"dualTarget[r.id][f][p]+'\\n'+"+point)
    (OUT/PAGE).write_text(html.replace('回答语言与典型色','同一原场上的典型色与实际选色'),encoding='utf8')
    shutil.copyfile(TEST/'view-check.json',OUT/'view-check.json')
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['noun'],measured=True) for r in rows])

def report(rows,s,fs):
    p=s['primary'];v=read(OUT/'validation.json');peer=s['opposite_answer'];index=read(OUT/'material-index.json')
    table=['|预测器使用的输入|典型色预测器命中人类参照（80 题）|答色预测器命中人类参照（80 题）|典型色预测器命中实际答色（73 题）|答色预测器命中实际答色（73 题）|','|---|---:|---:|---:|---:|']
    for arm,k,label in [('same',MAIN,'B39 答前，同作答语言'),('cross',MAIN,'B39 答前，换作答语言'),('same','after39/0','B39 物名末'),('same','write20/3','B20 答前 MLP 写入'),('same','category','物类先验'),('same','static_mean','静态物名嵌入均值')]:
        table.append('|'+label+'|'+'|'.join(str(x) for x in s['overall'][arm][k]['hits'])+'|')
    vals=p['mean'];individual={k:np.mean([f['S']-f['baselines'][k] for f in fs]) for k in BASE}
    cases=[r for r in rows if r['frame']==0 and (r['noun'],r['language']) in [('musical keyboard','English'),('kiwi','English'),('cattle','Chinese'),('guacamole','Chinese')]]
    text=f"""# 同一段模型状态，能把物体的典型色和模型实际会说的颜色区分开吗？

两套读出器看到相同的原生状态，训练物名、样本数和参数预算完全相同。一套学习预测人类给出的典型色，另一套学习预测模型自然说出的基本色。在测试的 20 个物名家族中，答前两套读出都有预测力；检验两种目标能否被分别识别时，可用的分歧家族只有 {p['n']} 个，低于事前功效门。在这个范围内不能确认已区分“记得什么”和“说出什么”。

训练来自 Phase 3201 的 53 个家族，仅用与测试相匹配的英文提问。测试使用 Phase 3200 的另外 20 个物名、80 次自由作答。没有物名或家族重叠。两批都已曝光，本轮是跨运行发现复核。两轮模型权重、分词器、原生 BF16 精度、读出位置和生成配置一致。对每种测试句式，训练用另一个句式，且同一训练物名要在两种回答语言下都有可解析的完整回答。训练分别保留 {sorted(set(s['training_rows']))[0]} 和 {sorted(set(s['training_rows']))[-1]} 个家族。这样可同预算比较，但不覆盖频繁产生复杂答词的训练物体。两种预测器的逐题分数先保存并计算哈希，再接入测试端答案。

"""+'\n'.join(table)+f"""

测试中全部 80 题都自然结束，73 题给了指定语言的基本色词。另有 5 个细分或复合色、1 个只说材料、1 个答错语言，单独保留；多色列表与截断均为 0。只看同一物名在另一语言条件下的实际答词，也能在两侧均有效的 {peer['actual_n']} 条中猜中 {peer['actual_hits']} 条实际答色。这一对照已经看过同物名的另一个答案，不能视为事前预测。各读出逐题分数和按语言分列的混淆矩阵已保存。

**两种目标有分歧时**，20 条可评分回答来自 8 个物名。对每题，用两套分数计算 U = 典型色预测器给人类色相对实际色的领先分，V = 答色预测器给实际色相对人类色的领先分。S = (U+V)/2。先在家族内平均，再用该家族四个简单基线中最高的 S 作对照。家族等权结果 U 为 {vals[0]:+.3f}、V 为 {vals[1]:+.3f}，答前 B39 的 S 相对基线为 {vals[3]:+.3f}，冻结门要求至少 +0.020。事后为每个家族选最高基线是较严格的比较。相对固定类别先验为 {individual['category']:+.3f}，相对固定静态物名嵌入均值为 {individual['static_mean']:+.3f}。

有 {p['positive']}/{p['nonzero']} 个分歧家族的增量为正。单侧符号检验以家族为单位，假定独立、零假设下正负方向等可能。若真实情况是 80% 家族增量为正，事先要求至少 80% 检出概率，首次达到该条件为 {p['min_n']} 个非零分歧家族。本批实际功效约 {p['power']:.1%}。按预注册只报告描述值；8 个家族的重采样区间也不稳健。模型实际答色与人类参照相同的题不具备区分这两个目标的能力。

|物名与作答语言（直接问法）|人类典型色|模型原答|典型色预测器|答色预测器|
|---|---|---|---|---|
"""+'\n'.join(f"|{r['noun']} · {r['language']}|{r['reference']}|{r['output']}|"+'|'.join(COLORS[int(np.argmax(a))] for a in r['prediction']['same'][MAIN])+'|' for r in cases)+"""

例如 musical keyboard，数据参照为白色，模型答 Black。典型色预测器猜黑，答色预测器反而猜白。kiwi 的两套预测器都猜绿，模型这次答 Brown；题面没有说明是果肉还是外皮。保留了所有其它重复、正确、相反或无效的回答。

**下一批材料。** 准备了四份尚未发出的英文盲评表，每份覆盖小苏打、可可、肉桂与抹茶四种干粉，明确所评的是混合前的粉末。用四种顺序平衡位置；小苏打与限定含脂量的可可交替使用真实名称，肉桂和抹茶做相同名称对照。参加者可以回答多种颜色、不确定或不了解。现有人类回答数为 0。粉末所指与题面没有跨名称的人类参照前，继续保留材料缺口。
"""
    for term,r in index['terms'].items():
        text+=f"\n- {term}：私有逐题索引匹配 {r['total'] if r['total'] is not None else '无'}。"
    text+=f"""

上面按模型快照查资料，只读取总数。中心报告的索引遗漏为 {next(iter(index['terms'].values())).get('omissions','无')}，关键词的零匹配不能给出全库未测物体或未曝光家族的证明。此次只准备了问卷，没有招募及提交。正式确认仍需另行冻结身份、部位、人类参照、家族划分和行为门。对照这批的覆盖率，若每个新家族各有 40% 的独立概率产生可用的非零分歧，约 52 个家族才有 80% 的机会达到上述功效条件；若此概率为 20%，约需 105 个家族。这是设计情景，不能当作新材料的已知分歧率。

推理范围限定为可读出性。想检验记忆，应先有足够稳定且词义明确的物体参照；想检验最后的选词，宜利用原模型自己的候选词分数并控制词频和语言。两者只有在足量分歧上可区分、且行为门通过，才值得定位与阻断上游写入或下游重读。旧行为门仍未过，本轮新增模型前向 0 次，因果干预 0 次。

用独立奇异值分解核对答前两种目标和两种迁移设置，最大误差 {v['svd_max_error']:.2g}，核对 {v['native_shards']} 份原场和 {v['checked_input_pairs']} 对指令前相同的输入。按哈希验收预先写下的待测分数，共核查 {v['per_field_vectors']:,} 条十一维分数向量。

运行 {s['run']}。执行 unaided_dual_target.py history / freeze / analyse、盲评表与中心计数、逐题重算、浏览器检查及正式读回。完整原场可经两份父运行的哈希重复核验。

[逐题 3D 与两套预测]({PAGE}) · [原答及分数](case_results.jsonl) · [全部分歧家族](disagreements.json)
"""
    (OUT/'研究结果.md').write_text(text,encoding='utf8')

if __name__=='__main__':
    s=read(OUT/'conclusion.json');rows=lines(OUT/'case_results.jsonl');fs=read(OUT/'disagreements.json')
    audit(rows,s,fs);view(rows);report(rows,s,fs)
