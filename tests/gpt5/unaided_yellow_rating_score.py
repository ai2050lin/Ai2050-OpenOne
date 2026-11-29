"""Reproduce CoDa's aggregation and join masked answer annotations by immutable IDs."""
from collections import Counter, defaultdict
from math import comb
import re
import numpy as np
from scipy.stats import kendalltau

from real_object_color_material import COLORS
from unaided_yellow_calibration import OUT, PARENT, ENTRY, digest, read, save, file_sha, lines, write_lines

KINDS = {'basic','fine','multiple','qualified','unresolved','truncated','statement'}
def reaggregate(submitted,ref):
    raw=np.array(submitted,dtype=float)
    if not len(raw):
        return dict(available=False,reason='没有可匹配的原始评分')
    if not np.isin(raw,np.arange(6)).all() or np.any(raw.sum(1)==0):
        return dict(available=False,reason='评分缺失或总和为零')
    normalized=raw/raw.sum(1,keepdims=True)
    retained=list(range(len(raw)))
    while retained:
        vectors=normalized[retained]
        group=vectors.mean(0)
        cor=np.array([kendalltau(v,group).statistic for v in vectors])
        i=int(np.nanargmin(cor)) if np.isfinite(cor).any() else 0
        if cor[i]>=0:break
        retained.pop(i)
    error=float(np.max(abs(group-ref))) if retained else None
    verified=error is not None and error<=1e-6
    result=dict(available=verified,submitted=len(raw),submitted_bins=[int((raw[:,-1]==j).sum()) for j in range(6)],
                max_error=error,retained=len(retained) if verified else None,
                filtered_bins=[int((raw[retained,-1]==j).sum()) for j in range(6)] if verified else None)
    if not verified: result['reason']='原始评分重算未在冻结误差内还原发布的十一色权重'
    return result

def analyse():
    plan=read(OUT/'protocol.json')
    for n,h in plan['analysis']['selection']['dependencies'].items():assert file_sha(ENTRY.with_name(n))==h
    hist=read(OUT/'history.json');rid=read(PARENT/'closeout.json')['run']
    assert all(file_sha(PARENT/n)==h for n,h in hist['parents'][rid]['files'].items())
    questions=lines(OUT/'questions.jsonl');old=lines(PARENT/'case_results.jsonl');raw=lines(PARENT/'native-answers.jsonl')
    source=read(OUT/'source.json')
    scores=OUT/'ratings-source.jsonl'
    if scores.is_file():
        assert file_sha(scores)==source['files'][scores.name]['sha256']
        wanted={q['id'] for q in questions}; all_raw=defaultdict(list);seen=set()
        for r in lines(scores):
            if r['class_id'] not in wanted or not r.get('included'):continue
            key=r['class_id'],r['worker_id'];assert key not in seen;seen.add(key)
            all_raw[r['class_id']].append([r[c] for c in COLORS])
        save(OUT/'anonymous-ratings.json',dict(colours=COLORS,rows=dict(all_raw)))
    all_raw=read(OUT/'anonymous-ratings.json')['rows']
    masked=lines(OUT/'masked.jsonl');codes=lines(OUT/'semantic-codes.jsonl')
    annotations={r['key']:r for r in codes}
    assert len(codes)==len(annotations)==len(masked) and {m['key'] for m in masked}==set(annotations)
    for m in masked:
        a=annotations[m['key']]; assert a['kind'] in KINDS and a['language'] in ('Chinese','English','mixed','unknown')
        assert (a['kind']=='truncated')== (not m['eos'])
        assert not a['assert_yellow'] or (m['eos'] and a['kind'] in ('fine','basic','statement') and a['mention'])
    rows=[];family={}
    for q,o,g in zip(questions,old,raw,strict=True):
        assert q['case_id']==o['case_id']==g['case_id'] and o['eos']==g['eos'] and o['output']==g['output']
        a=annotations[digest([3202,o['output'],o['eos']])[:16]]
        assert q['expected']==o['reference']==COLORS[int(np.argmax(q['reference']))]
        if q['id'] not in family:
            family[q['id']]=dict(id=q['id'],noun=q['noun'],family=q['family_id'],modal=o['reference'],
                yellow_weight=q['reference'][-1],reference=q['reference'],strict_cases=[],human=reaggregate(all_raw.get(q['id'],[]),q['reference']))
        item=family[q['id']];assert item['reference']==q['reference']
        if o['yellow']:item['strict_cases'].append(o['case_id'])
        rows.append(dict(o,masked_code=a,source_run=rid,human_id=q['id'],published_yellow=item['yellow_weight']))
    write_lines(OUT/'case_results.jsonl',rows);save(OUT/'families.json',list(family.values()))
    neg=[f for f in family.values() if f['modal']!='yellow']
    yes=[f['yellow_weight'] for f in neg if f['strict_cases']];no=[f['yellow_weight'] for f in neg if not f['strict_cases']]
    p=diff=None
    if min(len(yes),len(no))>=3:
        arr=np.array(yes+no);diff=float(np.mean(yes)-np.mean(no))
        rng=np.random.default_rng(3202);n=len(yes);exceed=0
        for _ in range(49999):
            perm=rng.permutation(arr);exceed+=perm[:n].mean()-perm[n:].mean()>=diff-1e-14
        p=(1+int(exceed))/50000
    cells=[]
    for f in (0,1):
        for ask in ('English','Chinese'):
            for lang in ('English','Chinese'):
                rs=[r for r in rows if (r['frame'],r['ask'],r['language'])==(f,ask,lang) and r['reference']!='yellow']
                codes=[r['masked_code'] for r in rs]
                cells.append(dict(frame=f,ask=ask,lang=lang,n=len(rs),valid=sum(r['format_ok'] for r in rs),strict=sum(r['yellow'] for r in rs),
                    mentioned=sum(a['mention'] for a in codes),mentioned_complete=sum(a['mention'] and r['eos'] for r,a in zip(rs,codes)),
                    semantic=sum(a['assert_yellow'] for a in codes),requested=sum(a['assert_yellow'] and a['language']==lang for a in codes),
                    off_language=sum(a['language'] in ('English','Chinese') and a['language']!=lang for a in codes),kinds=dict(Counter(a['kind'] for a in codes))))
    prior=read(PARENT/'conclusion.json')
    assert all(c['strict']==b['false_yellow'] and c['valid']==b['valid_negative'] for c,b in zip(cells,prior['cells'],strict=True))
    save(OUT/'conclusion.json',dict(run=read(OUT/'registration.json')['id'],parent=rid,provenance=prior['provenance'],items=len(rows),
        families=len(family),non_yellow=len(neg),masked=len(masked),verified_human=sum(f['human']['available'] for f in family.values()),
        flagged=len(yes),unflagged=len(no),mean_flagged=float(np.mean(yes)),mean_unflagged=float(np.mean(no)),gap=diff,p=p,
        combinations=comb(len(neg),len(yes)),association_gate=diff is not None and diff>=.10 and p<=.05,cells=cells,
        previous_gate=prior['discovery_behavior_gate'],new_inferences=0,interventions=0))

