"""Independently verify basic-colour probabilities and make the exact archived questions inspectable."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from scipy.special import softmax
from eat_association_colour import D, TRANSFER, MIXTURE, MODEL, BASIC, TITLE, PAPER, NORM, read, save, lines, file_sha
from full_request_shift_score import by_word
from lexicon_specificity_material import decode
from full_request_shift import write_lines

PAGE='物品原值-3D.html'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def simple(p,positions):
    q=np.array([np.sum(p[ids]) for ids in positions.values()])
    return q / q.sum()


def view():
    questions=lines(D/'questions.jsonl')
    humans=read(D/'local-counts.json')
    fit=read(D/'fit-result.json')
    mat=read(D/'material-lock.json')
    ev=read(D/'forecast-evaluation.json')
    items=read(D/'per-item-scores.json')
    assert ev['passed'] and ev['fit_seal']==file_sha(D/'fit-result.json') and mat['sha']==file_sha(D/'local-counts.json')
    capacity=read(D/'capacity.json')
    params=fit['panels']['basic']
    pos=mat['token_ids']['basic']
    names=list(pos)
    assert set(names)==set(BASIC)
    norm=np.array(params['g'])
    with np.load(MIXTURE/'forecast.npz') as f:
        prior=dict(zip(f['ids'].tolist(),f['probability']))
    vocab={arm:by_word(TRANSFER/arm) for arm in ('word','color')}
    answers={arm:{x['case_id']:x for x in lines(TRANSFER/arm/'native-answers.jsonl')}
             for arm in vocab}
    originals={row['id']:row for row in items['model_answers']}
    paired=items['panels']['basic']
    metrics=[];objects=[];error=0.;allowed=[]
    for src in questions:
        arm=src['arm'];case=src['case_id'];kid=src['id']
        owner=humans.get(kid)
        a=answers[arm][case]
        z=decode(vocab[arm][case]).astype(float)
        first=int(z.argmax())
        assert a['first_id']==first and first==a['generated_ids'][0]
        p=softmax(z)
        actual=simple(p,pos)
        native=dict(token_id=first,bf16=int(vocab[arm][case][first]),logit=float(z[first]),probability=float(p[first]),
                    basic_mass=float(sum(p[ids].sum() for ids in pos.values())))
        source=dict(case_id=case,name=src['noun'],object_family=src['family_id'],arm=arm,prompt=src['prompt'],
                    exact_input_ids=src['input_ids'],output=a['output'],eos=a['eos'],native=native,
                    actual_basic_conditional=dict(zip(names,actual.tolist())),
                    human=dict(valid=owner['valid'],reason=owner.get('reason'),has_basic_support=owner.get('pool_support',{}).get('basic')) if owner else None)
        series=[actual]
        note='原模型历史答词 '+a['output']+'。'
        if kid in paired and arm=='color' and not src['anchor']:
            assert originals[kid]['color_case']==case
            base=simple(prior[kid],pos)
            h=np.array([humans[kid]['pools']['basic'][k] for k in names])
            factor=np.power((h+8*norm)/(h.sum()+8)/norm,params['own']['beta'])
            out=base*factor
            out/=out.sum()
            truth_error=float(np.dot(actual,np.log(actual/out)))
            error=max(error,abs(truth_error-paired[kid]['kl']['own_h']))
            source.update(own_basic_conditional=dict(zip(names,base.tolist())),
                adjusted_basic_conditional=dict(zip(names,out.tolist())),metrics=paired[kid],
                matched_name=originals[kid]['peer'])
            series+=[base,out]
            allowed.append(kid)
            note+=f" 条件基本色 KL {paired[kid]['kl']['own']:.3f} → {truth_error:.3f}。"
        elif arm=='color':
            note+=' 无合格联想配对修正，保留原答和词元原值。'
        lines3d=['原模型实测','冻结模型预测','加入第一联想']
        values=[dict(x=x,y=i,z=float(q[x]),label=lines3d[i]+' · '+k)
                for i,q in enumerate(series) for x,k in enumerate(names)]
        tokens=[dict(x=i,y=0,z=v,label='原题词元 '+str(i)) for i,v in enumerate(src['input_ids'])]
        objects.append(dict(id=case,name=src['noun']+' · '+arm,source=source,note=note,
            votes=values,tokens=tokens,aliases=[src['noun']],missing='原生值来自正式归档的同一题。'))
        metrics.append(src|dict(output=a['output'],eos=a['eos'],native=native,analysis=source.get('metrics'),model_measured=True))
    assert len(questions)==88 and len(set(allowed))==len(allowed)==24 and error<1e-10
    write_lines(D/'case_results.jsonl',metrics)
    checks=dict(exact_original_outputs=len(questions),native_first_logit_and_bf16=len(questions),
                independent_conditional_forward_calculations=len(allowed),max_KL_difference=error,
                source_votes_republished=False,case_map_sha=file_sha(D/'questions.jsonl'),associations=file_sha(D/'material-lock.json'))
    save(D/'validation.json',checks)
    save(D/'lookup.json',[dict(id=r['id'],name=r['source']['name'],aliases=[],measured=True) for r in objects])
    save(D/'conclusion.json',dict(result=ev,coverage=capacity,computed=checks))
    payload=dict(colours=names,items=objects,status='实测原值和原题均来自历史同一题。配对具备材料的 24 个问色原题可查看人类先验修正。')
    text=(HERE/'choice_palette_view.html').read_text('utf8')
    replacements={
        '英语十一色与德语共有五色':'人类第一联想与模型基本色预测',
        '人类选择比例':'基本色概率',
        "['英语十一色','英语条件五色','德语原值']":"['原模型实测','冻结预测','加入第一联想']",
        "['英语','德语']":"['原题 token']",
        '人类比例':'条件概率',
        'xaxis:axisX':'xaxis:axisX',
        '原词分词位置' :'原题 token 位置',
        'range:[0,8]':'range:[0,64]',
    }
    for a,b in replacements.items():text=text.replace(a,b)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    text=text.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',
           json.dumps(payload,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c'))
    (D/PAGE).write_text(text+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    tests=[]
    for noun in ('flour','bull','bee'):
        row=next(x for x in objects if x['source']['name']==noun and x['source']['arm']=='color')
        results=dict(id=row['id'],source=row['source'],alias=noun,missing=row['missing'])
        for mode in ('votes','tokens'):
            index=len(row[mode])-1
            results[mode]=dict(index=index,value=row[mode][index],count=len(row[mode]))
        tests.append(results)
    save(D/'view-check.json',dict(page=PAGE,n=len(objects),items=tests))
    report()


def report():
    ev=read(D/'forecast-evaluation.json')
    original=read(D/'per-item-scores.json')
    cap=read(D/'capacity.json')
    fit=read(D/'fit-result.json')
    basic=ev['panels']['basic']
    values=[]
    names={'shared':'共同问色分布','own':'固定模型自身预测','wrong':'固定模型加同类错名联想','open_word':'开放联想词共同先验'}
    for mode,name in names.items():
        v=basic['contrasts'][mode]
        lo,hi=v['interval']
        values.append(f"|{name}|{v['mean']:.3f}|[{lo:.3f}, {hi:.3f}]|{v['positive']}/12|")
    table='\n'.join(values)
    pp=original['panels']['basic']
    arms={x['id']:x for x in original['model_answers']}
    demos=[]
    for noun in ('flour','butter','toilet','bull','bomb','bee'):
        item=next(x for x in arms.values() if x['name']==noun)
        v=pp[item['id']]
        demos.append(f"|{noun}|{item['word_answer']}|{item['color_answer']}|{v['own_top']} → {v['adjusted_top']}|{v['gains']['own']:+.3f}|")
    cases='\n'.join(demos)
    all_answer=sum(x['answer_inside_panel'] for x in pp.values())
    same={mode:sum(r[mode]==r['observed_conditional_max'] for r in pp.values()) for mode in ('own_top','adjusted_top')}
    report=f"""# 人类第一联想改善了模型的基本色概率预测，三项门均通过

爱丁堡自由联想加入 Qwen3-14B 历史预测后，在相同的 24 个物名上，**基本色条件分布**的平均 KL 由 **{basic['kl']['own']:.3f} 下降到 {basic['kl']['own_h']:.3f} nat**。相对于共同颜色先验、原冻结模型预测以及同类错名，三项均达到事前规定的平均改善和置信区间要求。这里读的是模型旧答案的概率分布。24 个物名及原答案已在历史实验曝光，当前结果是新参照和新预测规则的回顾性验证。[EAT 作者研究发布]({PAPER}) · [原始调查引用]({NORM})

|比较基线|平均改善（nat）|校正同时区间|正向物对|
|---|---:|---:|---:|
{table}

开放关联词一行是描述性对照，问色的三项比较才是联合判据。对主要模型自身预测，基本色色组内众数命中由 {same['own_top']}/24 到 {same['adjusted_top']}/24。真实自然首词有 {all_answer}/24 落在这 11 种颜色的冻结词形集合中。整段答词、全词表首词和条件小词表众数的分母各自保留。

## 对照怎样成立

- 旧 53 个发现物名里有 {cap['fit_count']} 个与原始图谱 cue 精确对应且可回推分母。旧 42 个复核物名有 {cap['eval_count']} 个通过，在事前同类配对下形成 {cap['usable_pairs']} 对，其中 {cap['informative_pairs']} 对的基本色计数不同。对原 95 个物名共检查 {cap['graph_edges_checked']} 条相关有向边，包括 {cap['verified_singletons']} 条确切的单例记录。35 个物名没有精确词形，按原门保留为缺测。
- 以发表的第一联想计数加平滑，得同一物名相对人类共同联想分布的 log 偏移。模型先验按 11 个基本色词形的总质量重新归一化。只用发现家族拟合一个非负乘数，得到共同基线 {fit['panels']['basic']['prior']['beta']:.3f}，模型自身基线 {fit['panels']['basic']['own']['beta']:.3f}。原模型混合系数继续固定。同类错名用相同非负乘数和同一个模型基线，只改变供体。
- 原报告的 13 个细色词与三组 13 个普通词也有相同口径。每组只有 1 到 4 个发现物名有实际联想信号，覆盖相差明显。细色词相对模型自身的平均增益为 −0.011 nat，区间跨零。当前无法由这些辅助面板认定增益对颜色具有特异性。开放关联词预测也有增益，支持一般联想对行为的解释空间。
- EAT 数据由约 1970 年的英国英语联想任务产生。词义、词形与时代差异均须保留。原始 RDF 把词条 URI 重复为显示标签，首轮把整个 URI 当字面词导致身份核对中止。只修正 URI 标签的读法后，明确的 cue、response、count、frequency、试题及门槛未变。发现拟合因 NumPy 整数写入 JSON 报错，修正仅把整数转成 Python 的等价数值。两处均登记原代码与修正前状态，修复前未打开留出 logits。[EAT 原作者转存方法]({PAPER})

## 哪些题改进，哪些题留下反例

|物名|原关联词请求作答|原问色作答|色组内预测|相对模型自身改善|
|---|---|---|---|---:|
{cases}

88 道同一历史题的原答、token ID、首选 BF16 位、logit 和逐题真实色组概率均重新核对。其中 24 道问色能同时查看冻结预测和联想修正。在独立复算中，修正后 KL 与冻结评分器的最大误差小于 1e-10 nat。全程复用正式旧档，新增 GPU 前向为零。原物体真值 24 对、分歧 18 族与独立英语 36 对各继续采用既有准入。

最直接的下一项是从同题两种原请求中区别两种内部来源。先查能否锁定不含答案的相同前缀，以及同位同层的有效写入剂量。分别检验物名位置已有的早层关联信号与问色后读取该位置，沿辐射考虑残差旁路、注意力重读和下游 MLP。先固定新机制假设、候选、错名与同物问普通词的对照，再做原生恢复。旧题上的增益本身不定位某个存储部件。

[原模型逐词原值与 3D](物品原值-3D.html) · [88 道同题原答](case_results.jsonl)
"""
    (D/'研究结果.md').write_text(report,'utf8')


if __name__=='__main__':
    view()
