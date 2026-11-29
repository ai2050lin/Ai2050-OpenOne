"""Replay both one-token request variants; audit the independent within-pair factorial contrast."""
from collections import Counter
import numpy as np
from unaided_attribute_request import D,MODEL,COLORS,lines,read,save
from fresh_identity_view import PAGE,render

def review():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs={r['case_id']:r for r in lines(D/'questions.jsonl')};rs={r['case_id']:r for r in lines(D/'case_results.jsonl')}
    s=read(D/'conclusion.json');pairs=read(D/'pair-results.json');eos=read(D/'native.json')['eos']
    items=[];examples=[];maxerr=0.
    for p in pairs:
        records=[rs[i] for a in ('color','shape') for i in p['ids'][a]]
        a,b=[COLORS.index(k) for k in p['expected']];z=np.array([r['scores'] for r in records],float)
        for key in ('margin','normalized_margin'):
            data=z.copy()
            if key=='normalized_margin':
                data-=data.mean(1,keepdims=True)
                data/=np.maximum(np.linalg.norm(data,axis=1,keepdims=True),1.e-15)
            change=(data[0]-data[2])-(data[1]-data[3]);estimated=float((change[a]-change[b])/2)
            maxerr=max(maxerr,abs(estimated-p[key]))
        for v,w in zip(records[:2],records[2:],strict=True):
            q1,q2=qs[v['case_id']],qs[w['case_id']]
            assert [i for i,(x,y) in enumerate(zip(q1['input_ids'],q2['input_ids'],strict=True)) if x!=y]==[q1['changed_position']]
            for current in (v,w):
                q=qs[current['case_id']];gen=current['generated_ids'];ended=gen[-1] in eos
                assert ended==current['eos'] and tok.decode(gen[:-1] if ended else gen,skip_special_tokens=False)==current['output']
                assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
                pts=[[i,j,other['scores'][i],COLORS[i]+' · '+attr+' · '+str(other['scores'][i])]
                     for j,(attr,other) in enumerate((('color',v),('shape',w))) for i in range(len(COLORS))]
                raw=dict(input=q['prompt'],generated=gen,eos=ended,token=q['input_ids'][q['changed_position']],position=q['changed_position'],
                    prefix_span=q['span'],answer=current['output'],counterpart=w['output'] if current==v else v['output'],
                    scores=current['scores'],human_distribution=q['reference'],pair_margin=p['margin'],normalized_pair_margin=p['normalized_margin'])
                items.append(dict(id=q['case_id'],name=q['noun']+f" · 问法 {q['frame']+1} · "+q['attribute'],aliases=[q['noun'],q['id']],points=pts,source=raw,
                    text=f"人类典型色 {q['expected']}，问颜色答 {v['output']!r}，问形状答 {w['output']!r}；配对颜色 {q['other']}。未评分形状正确性，因果干预原值无。"))
        examples.append((p,records))
    assert maxerr<1.e-11 and len(items)==len(qs)
    render(D,items,'无档案同物名的颜色和形状请求',['基本色序号','请求（0 颜色、1 形状）','首步色词组原始分数'])
    page=(D/PAGE).read_text('utf8').replace('逐照片原始观察','本题请求与模型原值')
    page=page.replace("colors:r.color_codes,signed_confidence:'正值为肯定，负值为否定；绝对值为原把握度编码。0 表示无该属性字段。',observations:r.source","record:r.source")
    scores=[score for r in rs.values() for score in r['scores']]
    page=page.replace('cmin:0,cmax:r.source?4:10',f'cmin:{min(scores)},cmax:{max(scores)}')
    (D/PAGE).write_text(page,'utf8');v=read(D/'view-check.json')
    chosen=[max(examples,key=lambda t:t[0]['margin']),min(examples,key=lambda t:t[0]['margin'])]
    v['examples']=[]
    for p,records in chosen:
        for case_id in [records[0]['case_id'],records[2]['case_id']]:
            it=next(r for r in items if r['id']==case_id);v['examples'].append(dict(id=it['id'],name=it['aliases'][0],raw=it['source'],point=it['points'][15],index=15))
    save(D/'view-check.json',v)
    save(D/'validation.json',dict(answers=len(rs),single_token_changes=len(rs)//2,factor_contrasts=2*len(pairs),max_abs_error=maxerr,
        exact_prefix_pairs=s['equivalent_prefix'],prefix_pairs=s['prefix_count']))
    text=f"""# 只换问题中的一个词，模型会更偏向哪件物品的典型色？

本轮从上一轮的 175 个真实物名出发，全程不输入档案、色卡、候选色或答案。用相同的 WordNet 首义项大类和相同的物名 token 数筛选异色对；按预定哈希次序逐个保留，任一原名称家族只出现一次。获得 {s['pairs']} 对、{2*s['pairs']} 种物体、{len(rs)} 条实际提示。物名已经曝光，两个请求句式与这一对比是新的。人类典型色由 CoDa 资料给出，用于评分。根据行为选择容易的名字会夸大身份的作用，本轮配对只看身份、词形和外部参照。

每个物名的两个提示仅在 color / shape 处相差一个 token，读出时物名、问题长度、批形状和回答位置都一致。以一对物体 A、B 的参照色 a、b 为例，在每道题对同一基本色的单 token 拼写分数作 logsumexp。A 的 a 减 b 与 B 的 b 减 a 取平均，给出一道问法下的物对区分量 I；再用问颜色的 I 减问形状的 I，得到 D。假如问颜色把所有物品的某种颜色都抬高相同分数，这一项相减即消失。另在每道题内把十一色分数减均值、除以自身长度，再算 D，检查仅把原来整组色词分差放大的解释。归一化后仍只涉及选定的十一类英文色词。

|实测指标|问法一|问法二|
|---|---:|---:|
"""
    for label,key in [('问颜色，完整生成符合人类参照','correct'),('问颜色，完整生成一个基本色','color_word'),('问形状，自然结束且给出非基本色的非空回答','shape_noncolor'),('每对两名都答对典型色','both_objects_color_correct')]:
        text+='|'+label+'|'+'|'.join(f"{t[key]}/{s['pairs'] if key=='both_objects_color_correct' else t['n']}" for t in s['behavior'])+'|\n'
    for m,l in [('margin','原分数'),('normalized_margin','十一色归一化')]:
        text+=f"|{l} D 的均值|"+'|'.join(f"{v['mean']:+.4f}" for v in s['contrast'][m])+'|\n'
        text+=f"|{l} D 为正的物对|"+'|'.join(f"{v['positive']}/{s['pairs']}" for v in s['contrast'][m])+'|\n'
    text+=f"""
两问同时取较弱均值的单侧 95% 配对重抽下界，原分数为 {s['simultaneous_lower']['margin']:+.4f} logit，归一化后为 {s['simultaneous_lower']['normalized_margin']:+.4f}。完整行为门{'通过' if s['behavior_pass'] else '未过'}，预注册综合门{'通过' if s['passed'] else '未过'}。{s['equivalent_prefix']}/{s['prefix_count']} 组请求在物名前、物名末、句号三个位置的 B20、B39 原生残差均逐位相同。形状问题只用来测试请求的选择性，没有该物的形状真值，本轮未判断形状答案对错。两种问法重复用了同一批物对。

下面保留全体中原分差 D 最大与最小的两个例子，作为范围端点。

|物名与人类参照|问颜色的完整输出|问形状的完整输出|物对 D|
|---|---|---|---:|
"""
    for p,rr in chosen:
        text+='|'+', '.join(f'{n}（{c}）' for n,c in zip(p['names'],p['expected']))+'|'+', '.join(v['output'] for v in rr[:2])+'|'+', '.join(v['output'] for v in rr[2:])+f"|{p['margin']:+.3f}|\n"
    text=text.replace('问颜色的完整输出|问形状的完整输出','问颜色的实录输出（含截断）|问形状的实录输出（含截断）')
    cap=read(D/'protocol.json')['acquisition']['generation']['max_new_tokens']
    text+=f'\n冻结的生成上限为 {cap} 个 token（含结束符）。下表保留达到上限仍未结束的回答；无法从前缀判定它们最后会回答什么。\n\n'
    text+='|问法及请求|自然结束|达到上限仍未结束|以 The 开头且未结束|\n|---|---:|---:|---:|\n'
    for frame in (0,1):
        for attr in ('color','shape'):
            group=[r for r in rs.values() if r['frame']==frame and r['attribute']==attr]
            truncated=[r for r in group if not r['eos']]
            assert all(len(r['generated_ids'])==cap for r in truncated)
            text+=f"|问法 {frame+1}，{attr}|{len(group)-len(truncated)}|{len(truncated)}|{sum(r['first_text'].strip()=='The' for r in truncated)}|\n"
    text+='\n问法二的完整行为门失败。下一次应先在发现集校准简答句式与长度预算，单列首步色词分数、自然结束后的最终答案和截断。更换句式或预算须另行冻结。\n'
    text+="""
D 反映改变请求后物体之间的颜色竞争如何改变。题面只提供名称与问题，模型可以使用训练形成的知识或词语搭配。这里没有修改任何参数或选择性切断原生通路，尚不能把知识指定给某个头、某组神经元或一组唯一参数。第 3193 轮的提问前解码判定保持原样。下一步应盲报在没有测过的物名和问法上，哪个提问 token 之后首先出现可复现的物体特异增量，并与仅改变颜色输出尺度的基线比较；通过对应行为和测量门后，再对物名位置 MLP 写入、后继残差和回答位置重读分别干预、定幅对照和恢复。
"""
    text+=f"\n实验 {s['run']}。独立按物体、问题、参照色的交叉差重算 {2*len(pairs)} 个数值，最大误差 {maxerr:.2g}。复核全部原始提示分词、自由生成和结束符。[逐题 3D 色词原值]({PAGE}) · [全部实际回答及反例](case_results.jsonl)\n"
    (D/'研究结果.md').write_text(text,'utf8')

if __name__=='__main__':review()
