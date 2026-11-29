"""Recheck raw fields, exact prompts, all criteria and the original answers before publishing."""
import base64
import json
from pathlib import Path
import re
from itertools import combinations

import numpy as np

from unaided_cultivar_parts import OUT, ROOT, MODEL, COLORS, POSITIONS, read,save,lines,file_sha

PAGE='物品原值-3D.html'
FIELDS=('before20','write20','after20','after39')
PART={'skin':'外皮','outer flesh':'外层果肉','whole':'未指定部位'}
FAIL={'natural_end':'自然结束','format':'单一英语基本色词','all_kiwi':'猕猴桃四格','both_berry':'草莓两处同红',
    'beats_species':'超过同物种无品种名对照至少 25 个百分点','beats_unnamed':'超过无物名对照至少 25 个百分点','colour_margin':'绿黄首步双差至少 1'}

def describe_answer(output,eos):
    words=re.findall(r'[a-z]+',output.casefold())
    canonical={'grey':'gray','greenish':'green','brownish':'brown','yellowish':'yellow','reddish':'red'}
    mentioned=list(dict.fromkeys(canonical.get(s,s) for s in words if s in COLORS or s in canonical))
    other=[s for s in ('golden','gold','tan','beige','bronze','crimson','scarlet','lime') if s in words]
    depends=bool(re.search(r'\b(depends?|varies|vary|unspecified|uncertain|unknown|which (?:fruit|variety)|different fruits)\b',output,re.I))
    return dict(mentions=mentioned,additional_words=other,variation_or_missing_referent_marker=depends,eos=eos,
        surface_label=('达到上限' if not eos else '含变异或未指定提示' if depends else '包含多种基本色' if len(mentioned)>1 else
                       '包含一种基本色' if len(mentioned)==1 else '仅细分色词' if other else '未发现已列颜色词'))

def affirmative_colour(row):
    if not row['eos']:return None
    if row['basic']:return row['basic']
    name=re.escape(row['noun'])
    part=re.escape(row['part'])
    clause=rf'the {part} of a ripe {name} is typically (?:a vibrant )?\*\*([a-z]+)\*\*(?: color)?\.'
    match=re.fullmatch(clause,row['output'].strip(),flags=re.I)
    return match.group(1).lower() if match and match.group(1).lower() in COLORS else None


def review(w):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs=lines(w/'questions.jsonl');rs=lines(w/'case_results.jsonl')
    ans=lines(w/'native-answers.jsonl');meta=read(w/'native.json');out=read(w/'conclusion.json')
    variant_check=read(w/'variant-readout.json')
    assert variant_check['first_argmax_matching']==36 and variant_check['max_logsumexp_error']==0
    assert meta['exact'] and meta['positions']==POSITIONS and len(qs)==len(rs)==len(ans)==36
    mapped={}
    for q,r,a in zip(qs,rs,ans,strict=True):
        assert q['case_id']==r['case_id']==a['case_id'] and tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
        ids=a['generated_ids'];eos=ids[-1] in meta['eos'];assert r['eos']==eos and r['output']==tok.decode(ids[:-1] if eos else ids)
        words=variant_check['results'][r['case_id']]['variants']
        assert r['spelling_logsumexp']==dict(zip(COLORS,a['scores'],strict=True))
        assert r['scores']=={k:max(v) for k,v in words.items()}
        assert max(abs(np.logaddexp.reduce(np.array(words[k],dtype='float64'))-r['spelling_logsumexp'][k]) for k in COLORS)<4e-6
        if r['expected']:
            target=COLORS.index(r['expected'])
            assert abs(r['margin']-(max(words[COLORS[target]])-max(max(v) for k,v in words.items() if k!=r['expected'])))<1.e-8
        mapped[q['case_id']]=q,r
    for frame in out['frames']:
        rows=[r for r in rs if r['frame']==frame['frame']]
        measured=[r for r in rows if r['expected']]
        by={(r['subject'],r['part']):r for r in rows}
        assert frame['strict']==sum(r['basic']==r['expected'] for r in measured)
        assert frame['species']==sum(by['kiwi' if r['family']=='kiwi' else 'berry',r['part']]['basic']==r['expected'] for r in measured)
        assert frame['unnamed']==sum(by['fruit',r['part']]['basic']==r['expected'] for r in measured)
        h=by['hayward','outer flesh']['scores'];t=by['hort','outer flesh']['scores']
        assert abs(frame['D']-((h['green']-t['green'])-(h['yellow']-t['yellow'])))<1.e-8
    items=[];checks=[];labels={};scale=0;verified=0;prefixes={};triplets={}
    prefix_fields=('embed',*FIELDS)
    prefix_issues=[]
    for n,h in meta['files'].items():
        assert file_sha(w/n)==h
        with np.load(w/n,allow_pickle=False) as mat:
            bits={f:mat[f] for f in FIELDS}
            vals={k:(v.astype('uint32')<<16).view('float32') for k,v in bits.items()}
            summed=(vals['before20']+vals['write20']).view('uint32')
            assert np.array_equal(((summed+0x7fff+((summed>>16)&1))>>16).astype('uint16'),bits['after20'])
            verified+=summed.size
            scale=max(scale,max(float(abs(x).max()) for x in vals.values()))
            for j,cid in enumerate(mat['ids'].tolist()):
                q,r=mapped[cid]
                key=(q['id'],q['frame'])
                prefix=tuple(q['input_ids'][:q['sites'][0]+1])
                reference=prefixes.setdefault(key,(prefix,{f:mat[f][j,0].copy() for f in prefix_fields}))
                triplets.setdefault(key,[]).append((cid,len(q['input_ids']),n,{f:mat[f][j,0].copy() for f in prefix_fields}))
                assert reference[0]==prefix
                for field in prefix_fields:
                    original=reference[1][field];current=mat[field][j,0]
                    if not np.array_equal(original,current):
                        floats=lambda arr:(arr.astype('uint32')<<16).view('float32')
                        prefix_issues.append(dict(case=cid,field=field,unequal=int((original!=current).sum()),
                            max_abs=float(abs(floats(original)-floats(current)).max())))
                ref={'hayward':{'skin':'greenish brown','outer flesh':'medium green'},'hort':{'skin':'light brown','outer flesh':'medium yellow'},
                    'albion':{'skin':'red（外表 5R 3/7）','outer flesh':'red（内部 7.5R 4/11）'}}.get(q['id'],{}).get(q['part'],'无')
                margin='无' if r['margin'] is None else f"{r['margin']:+.2f}"
                label=f"{PART[q['part']]}　参照基本色领先分 {margin}　实际首词 {r['first_text']!r}"
                labels[cid]=dict(reference=ref,label=label,output=r['output'])
                tokens=[q['input_ids'][i] for i in q['sites']]
                items.append(dict(id=cid,name=q['noun'],frame=q['frame'],attr=PART[q['part']],prompt=q['prompt'],raw=r['output'],expected=ref,
                    ended=r['eos'],label=label,pos=q['sites'],tokens=tokens,
                    fields={k:[base64.b64encode(v.astype('<u2',copy=False).tobytes()).decode('ascii') for v in bits[k][j]] for k in FIELDS}))
                if cid in ('hort/0/1','fruit/1/0','albion/1/1'):
                    for p,k in enumerate(FIELDS):
                        ix=1831+p;checks.append(dict(id=cid,position=p,field=k,coordinate=ix,token=tokens[p],value=float(vals[k][j,p,ix])))
    assert len(items)==len(mapped) and len(checks)==12 and verified==36*4*5120 and len(prefixes)==12
    comparisons=[]
    for triplet in triplets.values():
        for (a,la,sa,xa),(b,lb,sb,xb) in combinations(triplet,2):
            delta={}
            for field in prefix_fields:
                x,y=[(v[field].astype('uint32')<<16).view('float32').astype('float64') for v in (xa,xb)]
                delta[field]=dict(max_abs=float(abs(x-y).max()),rel_l2=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),np.linalg.norm(y),1e-12)))
            comparisons.append(dict(a=a,b=b,padding_offset_difference=abs(la-lb),same_native_batch=sa==sb,delta=delta))
    assert len(comparisons)==36
    save(w/'prefix-integrity.json',comparisons)
    assert len(read(w/'old-kiwi.json'))==4
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page=Path(__file__).with_name('unaided_bilingual_view.html').read_text('utf8')
    page=page.replace('回答语言与典型色','水果品种与部位选色').replace('人类典型色 ','品种实物参照 ').replace('提问中的颜色词','所指部位末').replace('回答语言指令','问号')
    js=json.dumps(dict(items=items,scale=scale),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    page=page.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',js)
    (w/PAGE).write_text(page+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(w/'lookup.json',[dict(id=x['id'],name=x['name'],aliases=[x['name'].split()[0]] if ' ' in x['name'] else [],measured=True) for x in items])
    save(w/'view-labels.json',labels);save(w/'view-check.json',dict(page=PAGE,n=len(items),scale=scale,name='hort16a',checks=checks))
    save(w/'surface-codes.json',{r['case_id']:describe_answer(r['output'],r['eos']) for r in rs})
    save(w/'affirmative-descriptive.json',dict(status='Post-exposure exact-clause verification; original frozen scoring unchanged.',
        cases={r['case_id']:affirmative_colour(r) for r in rs if r['expected']}))
    save(w/'validation.json',dict(inputs_retokenized=len(mapped),original_answers_decoded=len(mapped),b20_roundtrip=verified,
        first_step_vectors=len(mapped),native_files_verified=len(meta['files']),frozen_thresholds_recomputed=True,
        same_name_prefix_triplets=len(prefixes),compared_name_end_fields=prefix_fields,numerical_prefix_exceptions=prefix_issues,
        fields=FIELDS,n_coordinates=5120,unmeasured='No native intervention, head outputs, individual G/U units or long-term storage measured.'))
    report(w,rs,out)


def report(w,rs,s):
    by={(r['subject'],r['part'],r['frame']):r for r in rs}
    subjects={'hayward':'Hayward 猕猴桃','hort':'Hort16A 猕猴桃','albion':'Albion 草莓','kiwi':'猕猴桃，省略品种','berry':'草莓，省略品种','fruit':'只说水果'}
    text=['# 固定水果品种，模型会按外皮和外层果肉选色吗？','',
        f"在本机 Qwen3-14B、原生 BF16、CUDA 上测试了 {len(rs)} 个无资料输入。{s['eos']}/{len(rs)} 个自由回答自然结束，{s['strict_format']}/{len(rs)} 个符合原定的单一英语基本色格式。保存了首步颜色分数和完整回答，包括不确定、范围外与未结束的答复。只有两个作物家族，本轮属于发现预试。",
        '', '比较的核心是 Hayward 与 Hort16A。品种登记表给两者的果皮分别标为带绿色调的棕和浅棕，外层果肉分别是绿和黄。草莓育种者的 Albion 资料给外表和内部的孟塞尔色相均为红，内部测量没有进一步分层。作为同色对照，它能检验模型是否遇到不同部位就改答。每个品种另有去掉品种名和去掉整项物名的相同问法。通用对象与整体问法不设唯一实物参照。现成的四条猕猴桃短题逐字复用。长题和短题均无任何颜色选项或档案。','',
        '|对象|部位|短题原答|长题原答|粗粒度参照|','|---|---|---|---|---|']
    for key,label in subjects.items():
        for part in PART:
            a,b=[by[key,part,f] for f in (0,1)]
            clean=lambda r:r['output'].replace('|','｜').replace('\n',' ↵ ') or '〈空〉'
            text.append(f"|{label}|{PART[part]}|{clean(a)}|{clean(b)}|{a['expected'] or '无'}|")
    text+=['','|问法|具名品种命中|省略品种名的同题对照|省略物名的同题对照|果肉绿黄首步双差|未过门的指标|','|---|---:|---:|---:|---:|---|']
    for g in s['frames']:
        bad='、'.join(FAIL[k] for k,v in g['gates'].items() if not v) or '无'
        text.append(f"|{'长' if g['frame'] else '短'}|{g['strict']}/6|{g['species']}/6|{g['unnamed']}/6|{g['D']:+.2f}|{bad}|")
    codes=read(w/'surface-codes.json')
    text+=['','**完整答词和严格格式的差别**','']
    for f in (0,1):
        g=[r for r in rs if r['frame']==f and r['expected']]
        extended=[r for r in g if not r['basic'] and r['eos'] and codes[r['case_id']]['mentions']==[r['expected']]]
        other=[r for r in g if not r['basic'] and r['eos'] and r['listed_shade']]
        missing=[r for r in g if not r['eos']]
        text.append(f"- {'长' if f else '短'}题的六个具名部位中，{len(extended)} 个自然结束的非单词回答只提到了目标基本色，{len(other)} 个符合预列的细分色写法，二者可能重叠。{len(missing)} 个在上限内未结束。仅提到某色也可能是否定或转折，仍以逐题原文判读，原门不改。")
    aff=read(w/'affirmative-descriptive.json')['cases']
    correct=[sum(aff[r['case_id']]==r['expected'] for r in rs if r['expected'] and r['frame']==f) for f in (0,1)]
    text+=['',f"看过原答后另行核对肯定句的主语、部位、谓语和颜色，每种问法的六条具名回答均可直接判读。短题按完整语义命中 {correct[0]}/6，长题 {correct[1]}/6。短题允许给颜色词，长题明确要求只写颜色词，两者还同时改变了背景和长度，不能只归因为句长。两种问法中 Hort16A 的外层果肉都明确答绿，参照是黄。省略品种名的猕猴桃也都答绿。草莓的两个部位均明确答红。这里的语义复核只补充解释原答，未参与原门。"]
    text+=['','只说“水果”的题目没有唯一颜色。模型要求补充物名或给出多种可能，是这个对照的实际行为；将它投到具体品种目标上的分数，只用于测量部位词本身能解释多少。']
    numerics=read(w/'validation.json')['numerical_prefix_exceptions']
    early_note=('五个所测字段逐位一致。' if not numerics else f'与各组三题中第一题逐一比较，五个所测字段中有 {len(numerics)} 项逐题字段比较出现数值差异，最大绝对差 {max(r["max_abs"] for r in numerics):.5g}。题目此时的真实前缀完全相同，不能把这样的数值差当成预测了未来的部位。')
    prefix=read(w/'prefix-integrity.json')
    for aligned,title in [(True,'填充后物名对齐'),(False,'填充后物名错位')]:
        sub=[r for r in prefix if (r['padding_offset_difference']==0)==aligned]
        if sub:
            changed=sum(r['delta']['after39']['max_abs']!=0 for r in sub)
            early_note+=f"{title}的 {len(sub)} 对中，{changed} 对在 B39 物名末出现数值差别，L2 相对差最大 {max(r['delta']['after39']['rel_l2'] for r in sub):.2%}。"
    early_note+='这些是采集一致性检查；数值差的原因仍需对齐位置、批次与计算内核后逐项复验。'
    text+=['','六个得分条件来自三个品种各两个部位。同一对照回答按对应品种的目标各评一次，这是反事实基线的计分办法；重复条件没有增加独立物体数。每题另存 11 个基本色的首步最高变体 logit。表中双差为（Hayward 果肉的绿分−黄分）−（Hort16A 果肉的绿分−黄分）。它能显示品种是否推动正确的相对方向。自由回答、受限色词分数与自然语言颜色修饰另列。','',
        f"严格行为门{'通过' if s['passed'] else '未过'}。即使两个问法给出相同结果，仍然只有两个作物家族。两品种长度和词汇熟悉度不同，不能据此断言某个坐标储存了属性。参考描述适用于相应品种、成熟度与组织；未代表所有个体。",
        '', '复用原先通用 kiwi 记录：两种英文问法分别要求用中、英文作答，四次都是棕色。裸物名的参照存在部位和词义歧义；本轮在题中明示水果并记录明确部位。旧行为门保留。','',
        '3D 在物名末、所指部位末、问号和答前显示 B20 的 MLP 写入前、写入量、写入后及 B39 输出的原始 5,120 个残差坐标。12 组同物名同问法的三种部位条件在物名末有相同前缀。'+early_note+'色标固定，点击可查原值。原生数据包含输入嵌入和物名跨度嵌入均值。没有采集单个注意力头或 MLP 中间单元，没有做阻断。下一轮应围绕实际失败条件核对完整答词和参照，利用已保存的首步分差与同题原值比较部位词默认猜测和品种特异调用。未通过充分独立家族的行为与预测门前，保持因果路线封存。','',
        '首步测量核对：共享采集器保存了同色词形的 logsumexp，冻结方案指定的是最大值。打开答案前登记了复算手续。使用每题答前 B39 原始 BF16 状态经过相同归一化和 LM 输出层，逐一重现 36 个全词表首选和 396 个已保存的 logsumexp（误差为零），再从各词形的原始分取最大值计算表中的双差。最初的逐题文件和汇总另存，供核对；没有重新生成答案。','',
        '[品种登记问卷，第 4 页](https://www.iponz.govt.nz/assets/pdf/PVR/Technical-questionnaires/kiwifruit.pdf) · [猕猴桃成熟研究](https://doi.org/10.1186/1471-2229-11-182) · [Albion 育种者测量，表 3](https://patents.google.com/patent/USPP16228P3/en) · [逐题 3D 原值](物品原值-3D.html)']
    (w/'研究结果.md').write_text('\n'.join(text)+'\n',encoding='utf8')


if __name__=='__main__':
    review(Path(read(OUT/'work.json')['work']))
