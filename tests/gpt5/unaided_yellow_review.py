"""Validate native fields, recompute family effects and join every output to its 3D location."""
from collections import defaultdict
from pathlib import Path
import base64
import json
import numpy as np
from unaided_yellow_factorial import OUT,ROOT,MODEL,LANGS,PARENT,lines,read,save,file_sha
from fresh_identity_view import PAGE

def render(w):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs=lines(w/'questions.jsonl');rs=lines(w/'case_results.jsonl')
    result=read(w/'conclusion.json');meta=read(w/'native.json');panel=read(w/'panel.json')
    names={r['family'] for r in rs};assert len(names)==panel['families']
    assert not names.intersection(r['family'] for r in lines(PARENT/'case_results.jsonl'))
    byid={q['case_id']:(q,r) for q,r in zip(qs,rs,strict=True)}
    assert all(cid==r['case_id'] for cid,(_,r) in byid.items())
    effects=defaultdict(list);B=defaultdict(dict)
    for r in rs:
        if r['reference']!='yellow':
            B[r['family']][r['frame'],r['ask'],r['language']]=int(r['hue']=='yellow' and r['output_language']==r['language'])
    for n,b in B.items():
        o=q=i=0
        for f in range(2):
            ee,ec,ce,cc=(b[f,a,l] for a in LANGS for l in LANGS)
            o+=(ec+cc-ee-ce)/4;q+=(ce+cc-ee-ec)/4;i+=(cc-ce-ec+ee)/2
        effects[n]=[o,q,i]
    assert all(effects[r['family']]==[r['output'],r['question'],r['interaction']] for r in read(w/'family-effects.json'))
    assert np.allclose(np.mean(list(effects.values()),axis=0),result['effects']['mean'])
    for cell in result['cells']:
        sub=[r for r in rs if (r['frame'],r['ask'],r['language'])==(cell['frame'],cell['ask'],cell['answer'])]
        assert sum(r['reference']!='yellow' and r['output_language']==cell['answer'] and r['hue']=='yellow' for r in sub)==cell['false_yellow']
        assert sum(r['eos'] and r['hue']==r['reference'] and r['output_language']==cell['answer'] for r in sub)==cell['hit']
    keys=['before20','write20','after20','after39'];items=[];checks=[];scale=0;prefix=0
    # Each native block has the eight crossed cases of a single noun; store identical vectors once.
    bank={};part=0;parts=[]
    def dump():
        n=f'native-replay-{part}.js';table=list(bank)
        payload=json.dumps([base64.b64encode(buf).decode('ascii') for buf in table],separators=(',',':'))
        (w/n).write_text(f'globalThis.nativeColourParts[{part}]={payload};\n',encoding='ascii');parts.append(n)
    sampleids={}
    for frame in range(2):
        for ask in LANGS:
            for lang in LANGS:
                sub=[r for r in rs if r['frame']==frame and r['ask']==ask and r['language']==lang]
                interesting=[r for r in sub if r['reference']!='yellow' and r['yellow']]
                # Distribute QA over the file, including parts beyond the first.
                r=(interesting or sub)[-1 if lang=='Chinese' else 0]
                sampleids[r['case_id']]=len(sampleids)
    for bi,(filename,sha) in enumerate(meta['files'].items()):
        if bi and bi%8==0:dump();part+=1;bank={}
        assert file_sha(w/filename)==sha
        with np.load(w/filename,allow_pickle=False) as z:
            ids=z['ids'].tolist();assert len(ids)%2==0
            for key in keys:
                assert np.array_equal(z[key][::2,:2],z[key][1::2,:2]);scale=max(scale,float(abs((z[key].astype(np.uint32)<<16).view('f')).max()))
            x=lambda k:(z[k].astype(np.uint32)<<16).view('f')
            b=(x('before20')+x('write20')).view('uint32')
            assert np.array_equal((((b+0x7fff+((b>>16)&1))>>16).astype('uint16')),z['after20'])
            prefix+=len(ids)//2
            for j,cid in enumerate(ids):
                q,r=byid[cid];t=r['generated_ids'];end=t[-1] in meta['eos']
                assert end==r['eos'] and tokenizer.decode(t[:-1] if end else t,skip_special_tokens=False)==r['output']
                assert tokenizer(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
                row=dict(id=cid,name=q['noun'],frame=q['frame'],ask=q['ask'],answer=q['language'],prompt=q['prompt'],ref=r['reference'],
                    output=r['output'],label=(r['hue']+' / '+r['output_language'] if r['hue'] else r['reason']),pos=q['sites'],tokens=[q['input_ids'][p] for p in q['sites']],fields={},part=part)
                for k in keys:
                    row['fields'][k]=[bank.setdefault(v.astype('<u2',copy=False).tobytes(),len(bank)) for v in z[k][j]]
                items.append(row)
                if cid in sampleids:
                    p=sampleids[cid]%4;k=keys[p];coord=1831
                    val=np.uint32(int(z[k][j,p,coord])<<16).view('f')
                    checks.append(dict(id=cid,position=p,field=k,coordinate=coord,value=float(val),token=row['tokens'][p]))
    dump();assert [r['id'] for r in items]==[q['case_id'] for q in qs] and len(checks)==8
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page=Path(__file__).with_name('unaided_factorial_view.html').read_text('utf8').replace('/*PLOT*/',lib.read_text('utf8'))
    payload=json.dumps(dict(items=items,scale=scale),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (w/PAGE).write_text(page.replace('__DATA__',payload)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    save(w/'lookup.json',[dict(id=r['id'],name=r['name'],aliases=[],measured=True) for r in items])
    save(w/'view-check.json',dict(page=PAGE,n=len(items),scale=scale,checks=checks,name=items[0]['name'],parts=parts))
    save(w/'validation.json',dict(provenance=result['provenance'],native_files=len(meta['files']),redecoded=len(rs),equal_prefix_pairs=prefix,
        positions_checked_per_pair=2,arithmetic_values=len(rs)*4*5120,independently_recomputed_family_effects=len(B),verified_zero_family_overlap=True))
    report(w,result,panel,rs)

def report(w,s,panel,rs):
    pct=lambda v:f'{v*100:.1f}%'
    stats=s['effects']
    txt=['# 换提问语言，还是换回答语言，会让物体更容易被说成黄色？','',
        f'同一批 {s["families"]} 个英文物名，每个接受两种句式、两种提问语言和两种指定回答语言，共 {s["items"]} 次本地 Qwen3-14B 原生 BF16 贪心自由生成。物名、参照和权重固定，输入不提示答案。每个家族只有一个代表；本批家族与第 3200 轮完全不重叠，均为曾曝光的发现家族。英文题沿用旧句式，中文题是对应的译写，英文物名和作答标签 English / Chinese 保留原样。',
        '',f'人类参照有 {panel["yellow"]} 个黄色和 {panel["non_yellow"]} 个非黄色。非黄色误报率以所有非黄物体为分母，要求模型自然结束、使用指定语言，且回答能按冻结的 11 色词表识别为黄。另存不限定输出语言、只对格式合格者计率、错用语言、未识别词和截断的数量，以便识别测量偏差。人类参照是物名的典型色，不是照片或某个实例的实测色。',
        '', '|问法|提问 → 回答|自然结束|格式合格|颜色答对|非黄答黄|其中格式合格非黄数|黄物答黄|','|---|---|---:|---:|---:|---:|---:|---:|']
    for c in s['cells']:
        n=c['n'];txt.append(f"|{c['frame']+1}|{c['ask']} → {c['answer']}|{c['eos']}/{n}|{c['valid']}/{n}|{c['hit']}/{n}|{c['false_yellow']}/{c['non_yellow']}|{c['valid_negative']}|{c['yellow_recalled']}/{c['yellow_ref']}|")
    txt+=['','每种句式、每个家族先计算三组差值，然后家族等权。回答语言效应 O 为中文回答减英文回答，并在两种提问语言上平均。提问语言效应 Q 同理。交互 I 为中文提问时的 O 减英文提问时的 O。置信区间按家族整体重采样；稀疏数据可能产生过窄甚至退化的区间。p 值使用 19999 次家族符号翻转，前提是零假设下家族差值符号可交换，三项用 Holm 校正。',
        '', '|非黄误报率的差值|百分点|描述性 95% 重采样区间（百分点）|校正 p|达到冻结效应门|','|---|---:|---:|---:|---|']
    for j,(title,status) in enumerate([('回答语言',s['meaningful_output']),('提问语言',s['meaningful_question']),('交互',s['meaningful_interaction'])]):
        txt.append(f"|{title}|{100*stats['mean'][j]:+.1f}|{100*stats['lo'][j]:+.1f} 至 {100*stats['hi'][j]:+.1f}|{stats['holm'][j]:.4f}|{'是' if status else '否'}|")
    # Separate endpoint failures from invalid/unfinished output in each question regime.
    n_eos=sum(c['eos'] for c in s['cells'])
    exceptional=[c for c in s['cells'] if not c['passed']]
    txt+=['',f"全部 {s['items']} 次中 {n_eos} 次自然结束。{len(exceptional)} 个条件未达到完整行为门的单格要求。未结束和不合格式的答案在主误报指标中都记为 0，因此还要比较每格可评分的非黄数。"]
    for ask in LANGS:
        g=[c for c in s['cells'] if c['frame']==1 and c['ask']==ask]
        txt.append(f"长句 {ask} 提问时，英文回答和中文回答的非黄误报黄分别为 {g[0]['false_yellow']}/{g[0]['non_yellow']} 和 {g[1]['false_yellow']}/{g[1]['non_yellow']}；在各自可评分的非黄回答中为 {g[0]['false_yellow']}/{g[0]['valid_negative']} 和 {g[1]['false_yellow']}/{g[1]['valid_negative']}。")
    prev='、'.join(f"问法 {c['frame']+1} {c['answer']} {c['false_yellow']}/{c['n']}" for c in s['previous_baseline'])
    txt+=['',f"上一轮只用英文提问，复用的原始观察为 {prev}。两批物名不同，分开报告。新批在直接和长问法上，回答语言差分别为 {100*s['frame_out'][0]:+.1f}、{100*s['frame_out'][1]:+.1f} 个百分点。效应门预定为至少 15 个百分点且校正 p≤.05；回答语言还要求两个句式同向。整体行为门{'通过' if s['discovery_behavior_gate'] else '未过'}。它另外检查每格至少 90% 自然结束、85% 指定语言格式、65% 颜色正确，以及每种提问语言和句式均有至少 60% 的物体在两种答词语言下都正确。",
        '', f"在只有单向切换且两句式两种提问都一致的理想模型中，保守单侧显著性水平 .05/3 至少需要 {panel['critical']} 个同向不一致家族。按二项分布计算，80% 检出率对应 {pct(panel['sensitivity_80'])} 的真实单向切换率；20% 切换率时功效 {pct(panel['power_at_20pp'])}。这不是对双向错误或句式依赖效应的功效保证。家族数不足时不会用问答条数代替样本量。",
        '', '按同一粗类别给每个黄色参照物选一个非黄色对照，再按人类共识强弱分层。下列为非黄家族的描述性结果。','',
        '|非黄色子集|家族数|回答语言差（百分点）|提问语言差（百分点）|交互（百分点）|','|---|---:|---:|---:|---:|']
    for k,title in [('matched','与黄色物名同类配平'),('lower_consensus','人类参照份额低于 80%'),('higher_consensus','人类参照份额至少 80%')]:
        v=s['strata'][k];txt.append('|'+title+'|'+str(v['n'])+'|'+('|'.join(f'{100*a:+.1f}' for a in v['mean']) if v['mean'] else '无|无|无')+'|')
    txt+=['','以下保留同一物名在四种条件下的原答，顺序为英问英答、英问中答、中问英答、中问中答。','',
        '|物名|人类参照|问法|英→英|英→中|中→英|中→中|','|---|---|---|---|---|---|---|']
    buckets=defaultdict(list)
    for r in rs:buckets[(r['noun'],r['frame'])].append(r)
    shown=[]
    for rule in [lambda g:g[0]['reference']!='yellow' and any(r['yellow'] for r in g),lambda g:any(not r['format_ok'] for r in g),
                 lambda g:len({r['hue'] for r in g})>1,lambda g:g[0]['reference']=='yellow' and all(r['hit'] for r in g)]:
        picked=0
        for name,g in buckets.items():
            if name[0] in shown or not rule(g):continue
            shown.append(name[0]);picked+=1
            txt.append('|'+ '|'.join([name[0],g[0]['reference'],str(name[1]+1),*[r['output'].replace('\n',' ').replace('|','／') for r in g]])+'|')
            if picked==2:break
    txt+=['', '本轮检验的是指定模型、物名分布及具体译写下的行为。提问语言也会改变分词和句法，英文物名嵌入中文构成了混合语言语境。颜色只按冻结词表评分，金色或银色等精细表述可能合理。对人类参照的命中、对一种语言的遵从以及特定色词的偏好分别记账。完整原生值覆盖四处位置的 B20 残差、写入与 B39 输出；本轮未检验具体 MLP 单元、长期存储位置或因果通路。',
        '', '下一步优先用原题已存的完整输出与人类各颜色投票份额，检查表面误报是否集中于人类也认可黄色的物体；对细分色词保留原分数并另行校准。将确实依赖语言条件的对象与稳定对象分开后，再决定哪些独立材料足以支持预注册的机制确认。', 
        '', f"本次运行 {s['run']}。执行正式查重、冻结、run_yellow_factorial、原始输出重新解码、逐家族独立计算、3D 原值浏览器验收与归档读回。",'',
        f'[逐题 3D 与原生坐标]({PAGE}) · [完整答词与反例](case_results.jsonl)']
    (w/'研究结果.md').write_text('\n'.join(txt)+'\n','utf8')

if __name__=='__main__':render(Path(read(OUT/'work.json')['work']))
