"""Offline 3D replay and plain-language results for the layout calibration."""
import base64
import json
from pathlib import Path
import numpy as np

from unaided_native_layout import ROOT,OUT,ENTRY,PARENT,FIELDS,read,save,lines,file_sha
from unaided_layout_score import floats
from unaided_cultivar_review import PAGE,PART


def render(w):
    qs={r['case_id']:r for r in lines(w/'questions.jsonl')}
    rows={r['case_id']:r for r in lines(w/'case_results.jsonl')}
    s=read(w/'conclusion.json'); v=read(w/'validation.json'); items=[];checks=[]; labels={};scale=0
    vectors=[]; index={};anchors={};errors=[]
    for n,h in read(w/'native.json')['files'].items():
        assert file_sha(w/n)==h
        with np.load(w/n,allow_pickle=False) as data:
            fields={f:data[f] for f in FIELDS}
            for j,cid in enumerate(data['ids'].tolist()):
                q=qs[cid];r=rows[cid];tokens=[q['input_ids'][pos] for pos in q['sites']]
                refs={};title=f"{PART[q['part']]} · 起点 {q['start']} · 行 {j+1} · {q['layout']} · 重复 {q['repeat']}"
                for k,field in fields.items():
                    refs[k]=[]
                    for z in field[j]:
                        raw=z.astype('<u2',copy=False).tobytes()
                        if raw not in index:
                            index[raw]=len(vectors);vectors.append(base64.b64encode(raw).decode('ascii'))
                            scale=max(scale,float(abs(floats(z)).max()))
                        refs[k].append(index[raw])
                    if q['layout']=='right0' and q['rotation']==0 and q['repeat']==0:
                        anchors[q['source'],k]=floats(field[j,0]).astype(np.float64)
                    if q['rotation']==0 and not q['repeat'] and q['start']>0 and k in ('before20','write20','after20','after39'):
                        x=anchors[q['source'],k];y=floats(field[j,0]).astype(np.float64)
                        errors.append(dict(id=cid,field=k,relative_l2=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),np.linalg.norm(y),1e-12)),
                                           max_abs=float(np.max(np.abs(x-y)))))
                label=title+f"　绿分减黄分 {r['gap']:+.3f}"
                labels[cid]=dict(reference=q['expected'],output=r['first_text'],label=label)
                items.append(dict(id=cid,name=q['noun'],frame=q['frame'],attr=title,prompt=q['prompt'],raw=r['first_text'],
                    expected=q['expected'],label=label,pos=q['sites'],tokens=tokens,fields=refs))
                if j==0:
                    t=q['trial'];k=FIELDS[t%len(FIELDS)];pos=t%4;i=210+t
                    checks.append(dict(id=cid,field=k,position=pos,coordinate=i,token=tokens[pos],value=float(floats(fields[k][j,pos,i]))))
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page=ENTRY.with_name('unaided_bilingual_view.html').read_text('utf8')
    page=page.replace('回答语言与典型色','无档案原题的颜色分数与计算位置').replace('人类典型色 ','品种实物参照 ').replace('提问中的颜色词','所指部位末').replace('回答语言指令','问号')
    page=page.replace('实际回答 ','本轮首词 ').replace("(r.ended?'已结束':'截断')","'仅测生成第一步'").replace('unpack(r.fields[f][p])','unpack(data.vectors[r.fields[f][p]])')
    page=page.replace('<option value="before20">','<option value="embed">输入嵌入</option><option value="attention0">B0 注意力聚合（输出投影前）</option><option value="after0">B0 写入后</option><option value="before20">')
    payload=json.dumps(dict(items=items,scale=scale,vectors=vectors),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (w/PAGE).write_text(page.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',payload)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(w/'lookup.json',[dict(id=x['id'],name=x['name'],aliases=[x['name'].split()[0]],measured=True) for x in items])
    save(w/'view-labels.json',labels);save(w/'view-check.json',dict(page=PAGE,n=len(items),scale=scale,name='hort16a',checks=checks))
    assert len(checks)==13 and len(items)==104
    aligned=[z for z in v['prefix_pairs'] if z['same_start']]
    shifted=[z for z in v['prefix_pairs'] if not z['same_start']]
    changed=[z for z in v['offset_changes'] if z['offset']!=0]
    text=['# 无档案条件下，改变计算位置能解释两个品种的答色差异吗？','',
          '上一轮 36 个真实自由回答中，模型在两种问法里都把 Hayward 和 Hort16A 的外层果肉答为绿色。实物参照分别为绿和黄。本轮只复用其中八道原题，包括两品种、果皮和外层果肉、短问与长问。在同一本机 Qwen3-14B 上固定输入文字、token、逻辑位置、模型快照与精度，只改变实际张量中的填充或批次行。每一格收集生成第一步的全词表分数。104 是计算观测数，只有一种作物和八个原题。','',
          '用绿、黄各词形的最高原始分计算 G = 绿分 − 黄分。正值表示若只比较这两个色词，绿更受偏好。D = Hayward 的 G − Hort16A 的 G。同布局 D 配对使用同一条填充规则，独立最坏下界允许两道题各自取最不利的布局。','',
          '|果肉问法|Hayward 的 G 范围|Hort16A 的 G 范围|原始 D|同布局 D 范围|独立最坏下界|',
          '|---|---:|---:|---:|---:|---:|']
    for f in s['frames']:
        ds=list(f['paired'].values()); fmt=lambda a:f'{min(a):.3f} 至 {max(a):.3f}'
        text.append(f"|{['短问','长问'][f['frame']]}|{fmt(f['hayward'])}|{fmt(f['hort'])}|{f['original']:.3f}|{fmt(ds)}|{f['lower']:.3f}|")
    text+=['','复核结果','']
    for k,desc in [('repeat_and_row_exact','完全重复和仅换行时，所存全词表和原场逐位相等'),('fixed_start_prefix_exact','物名位置对齐时，改变后续部位词仍逐位重现共同前缀'),('parent_replay_exact','旧布局重现旧存原场、首词和全部已登记词形分数'),('all_winners_stable','八道题各自的全词表首选在所有布局保持')]:
        text.append(f"- {desc}，{'通过' if s['technical'][k] else '未通过'}。")
    changes=lambda pairs,k:sum(not z['equal'][k] for z in pairs)
    save(w/'name-offset-errors.json',errors)
    assert len(errors)==len(changed)*4
    maxerr=lambda k:max(z['relative_l2'] for z in errors if z['field']==k)
    text+=['',f"同物名同问法的果皮／果肉配对中，物名位置对齐时 B39 出现差异 {changes(aligned,'after39')}/{len(aligned)} 对，错位时 {changes(shifted,'after39')}/{len(shifted)} 对。相对起点 0 的 {len(changed)} 项非零起点对照中，B0 物名及之前的 Q/K/V 全部字节相同 {sum(z['qkv_same'] for z in changed)} 项；B0 注意力聚合及整层结束时分别有 {sum(z['unequal_name']['attention0']>0 for z in changed)}、{sum(z['unequal_name']['after0']>0 for z in changed)} 项出现物名末差异。到 B20 的 MLP 写入之前已有 {sum(z['unequal_name']['before20']>0 for z in changed)} 项出现差异，到 B39 有 {sum(z['unequal_name']['after39']>0 for z in changed)} 项。物名末最大相对 L2 差（分母取两状态范数的较大者）在 B20 写入后为 {maxerr('after20'):.2%}、B39 为 {maxerr('after39'):.2%}。中间未测边界的首次分叉层仍未知。", '',
          '逐问法冻结判据','']
    for f in s['frames']:
        yes=lambda v:'通过' if v else '未过'
        text.append(f"- {['短问','长问'][f['frame']]}的独立下界 ≥ 1 为{yes(f['lower_ge_1'])}，同布局 D 相对原值的最大变化为 {f['max_paired_deviation']:.3f}，按预定 ≤ 0.5 为{yes(f['within_half_logit'])}。")
    text+=['','品种名改变分数可以帮助区分两种解释：模型可能检索了具体品种的属性，也可能只改变了对常见“绿果肉”的确信程度。两种解释都容许两个物体最后给出同一答案。品种与名称拼写、长度和熟悉度在这对题上仍然一起变化。原自由作答的行为门维持未过，单个头、MLP 神经元、参数储存位置及其他作物都未在本轮验证。','',
          '下一阶段优先使用有独立实物参照、同大类不同色且名字不含色词的对象，在未见对象和未见问法上检验模型能否自由答对两侧。共同前缀固定物理起点，读取真实末词。只有跨家族的行为达到冻结标准，再比较物名末 MLP 写入、答前注意力传递及同层等幅对照，保留错题。','',
          '[逐题 3D 原值](物品原值-3D.html) · [逐题首词与绿黄分](case_results.jsonl)']
    (w/'研究结果.md').write_text('\n'.join(text)+'\n',encoding='utf8')


if __name__=='__main__':render(Path(read(OUT/'work.json')['work']))
