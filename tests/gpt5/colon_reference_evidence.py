"""Seal external-identity and natural-answer matches before reading treated word distributions."""
from collections import Counter,defaultdict
from pathlib import Path
import json,re
import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest
from colon_reference_conflict import D,SOURCE,CONT,EARLY,TYP,WORDNET,WN_SHA,COLORS,RULE,read,rows,write_rows,save,file_sha,digest
from within_class_colour import taxonomy,normalized

def name_key(s):
    n=normalized(s)
    return {'schoolbus':'school bus','sportscar':'sports car'}.get(n,n)

def check_frozen():
    p=read(D/'protocol.json')
    assert read(D/'registration.json')['state']=='running' and digest(p)==read(D/'preflight.json')['plan_sha256']
    for n,h in p['analysis']['selection']['code'].items():assert file_sha(Path(__file__).with_name(n))==h
    assert file_sha(D/'questions.jsonl')==p['dataset']['questions_file_sha256']

def native_answers():
    # SQLite projects only the permitted original arm of the mixed parent file.
    import sqlite3
    db=sqlite3.connect(':memory:');out={}
    query="SELECT json_extract(?1,'$.case_id'),json_extract(?1,'$.arms.native'),json_extract(?1,'$.native_colour'),json_extract(?1,'$.eligible'),json_extract(?1,'$.prompt')"
    with (CONT/'case_results.jsonl').open(encoding='utf8') as f:
        for line in f:
            cid,j,c,e,p=db.execute(query,(line,)).fetchone();out[cid]=(json.loads(j),c,bool(e),p)
    db.close();return out

def seal():
    check_frozen()
    if (D/'material-seal.json').exists():
        assert file_sha(D/'materials.jsonl')==read(D/'material-seal.json')['sha'];return
    qs=rows(D/'questions.jsonl');names={name_key(q['noun']) for q in qs}
    ref={h['name']:h for h in rows(TYP/'materials.jsonl') if h['name'] in names}
    refs=read(TYP/'material-seal.json');assert file_sha(TYP/'materials.jsonl')==refs['sha']
    ans=native_answers();base={q['case_id']:q for q in rows(EARLY/'questions.jsonl')}
    assert len(qs)==len({r['family'] for r in qs}) and file_sha(WORDNET/'wordnet.zip')==WN_SHA
    idx,syn,_,_=taxonomy();lemmas=defaultdict(set)
    for off,(words,*_) in syn.items():
        for w in words:
            n=name_key(w)
            if n in names:lemmas[n].add(off)
    old_scope={(v['name'],v['offset']):v for v in read(TYP/'scope-review.json')['reviews']}
    items=[]
    for q in qs:
        cid=q['case_id'];s=base[cid];assert (s['prompt'],s['input_ids'],s['family'],s['split'])==(q['prompt'],q['input_ids'],q['family'],q['split'])
        n=name_key(q['noun']);h=ref.get(n);human=h['human'] if h else []
        strong=[u for u in human if u['strong'] and u['scope']=='generic' and u['colour'] in COLORS]
        hues=sorted({u['colour'] for u in strong});R=hues[0] if len(hues)==1 else None
        if h:assert h['human_mode']==R
        correct_link=any(u['source']=='CoDa' and cid=='CoDa-'+u['id']+'-0' for u in strong)
        off=s['offset'];exact=off in lemmas[n];single=lemmas[n]=={off}
        scope=old_scope.get((n,off))
        identity=bool((correct_link or single) and not (scope and not scope['admitted']))
        A=None;native=None;reasons=[]
        if cid not in ans:reasons.append('无逐词自然续文')
        else:
            arm,old_colour,ok,p=ans[cid];assert p==q['prompt'];sc=arm['score']
            if ok and sc['state']=='affirmative' and sc['closed'] and sc['colour']==old_colour:A=sc['colour']
            else:reasons.append('自然首句未明确肯定同一基本色')
            native=dict(raw=arm['raw'],ids=arm['ids'],pieces=arm['pieces'],state=sc['state'],clause=sc['clause'],colour=sc['colour'],eos=arm['eos'],first_colour=old_colour)
        if not human:reasons.append('已封存调查无该名称')
        elif not strong:reasons.append('典型色调查未达原阈值或范围不符')
        elif not R:reasons.append('强典型色调查不一致')
        if not identity:reasons.append('名称与调查所指义项或范围未能唯一对齐')
        if R and A and R==A:reasons.append('自然回答与典型色相同')
        reasons=list(dict.fromkeys(reasons))
        kind='CoDa 人类评定' if cid.startswith('CoDa-') else ('VG 图像实例标注' if cid.startswith('VG-') else '见父调查')
        items.append(dict(q,normalized=n,A=A,R=R,identity=identity,matched_coda=correct_link,exact_lemma=exact,sense_count=len(lemmas[n]),
            offset=off,definition=syn[off][2],old_scope=scope,human=human,strong_sources=sorted({v['source'] for v in strong}),human_hues=hues,
            historical_reference=s['reference'],historical_reference_kind=kind,native=native,
            lexical_discordance=bool(A and R and A!=R),admitted=not reasons,reasons=reasons))
    write_rows(D/'materials.jsonl',items);save(D/'material-seal.json',dict(sha=file_sha(D/'materials.jsonl'),rule_sha=digest(RULE),count=len(items),
        source_hashes={k:file_sha(p) for k,p in [('typical',TYP/'materials.jsonl'),('parent_native',CONT/'case_results.jsonl'),('identity',EARLY/'questions.jsonl')]},
        opened='Human-only sealed survey, dictionary and unmodified Qwen answers. No treated vocabularies used for selection.'))
    print('sealed',len(items),'admitted',sum(r['admitted'] for r in items),flush=True)

def unpack(a):return np.left_shift(a.astype(np.uint32),16).view(np.float32).astype(np.float64)
def read_arm(bits,choices,meta):
    z=unpack(bits);zsum=logsumexp(z);arg=int(z.argmax())
    assert arg==meta['top'] and float(z[arg])==meta['winner']
    vals=[z[inds].tolist() for inds in choices];groups=[float(logsumexp(v)) for v in vals]
    assert np.allclose(np.exp(np.asarray(groups)-zsum),meta['colour_mass'],rtol=1e-10,atol=1e-13)
    return dict(top=arg,winner=meta['word'],logit=float(z[arg]),values=vals,group_logits=groups)

def evaluate():
    check_frozen();sealinfo=read(D/'material-seal.json');assert file_sha(D/'materials.jsonl')==sealinfo['sha']
    material=rows(D/'materials.jsonl');parent={v['case_id']:v for v in rows(SOURCE/'case_results.jsonl')}
    choices=read(SOURCE/'capture.json')['choices'];assert len(choices)==len(COLORS)==11
    sources=read(D/'history.json')['parents'][SOURCE.name]['hashes'];parts=defaultdict(list)
    for q in material:parts[parent[q['case_id']]['vocab']].append(q)
    out={}
    for name,qs in parts.items():
        assert file_sha(SOURCE/name)==sources[name]
        with np.load(SOURCE/name) as z:
            ids,normal=z['ids'],z['native']
            extra={a:z[a] for a in ('noun','rotated','restore')} if any(q['admitted'] for q in qs) else {}
            for q in qs:
                o=parent[q['case_id']];j=o['row'];assert ids[j]==q['case_id'] and o['eligible'] and all(o['checks'].values())
                base=normal[j];readouts={'native':read_arm(base,choices,o['metrics']['native'])}
                if q['native']:assert readouts['native']['top']==q['native']['ids'][0]
                margins={};effect=None;raw=None
                if q['admitted']:
                    assert not np.any(extra['restore'][j])
                    for a in extra:readouts[a]=read_arm(base^extra[a][j],choices,o['metrics'][a])
                    for a,d in readouts.items():margins[a]=d['group_logits'][COLORS.index(q['A'])]-d['group_logits'][COLORS.index(q['R'])]
                    assert margins['native']==margins['restore']
                    effect=margins['rotated']-margins['noun'];raw=margins['native']-margins['noun']
                out[q['case_id']]=dict(q,fields=name,parent_row=int(j),original_checks=o['checks'],dose_ratio=o['dose_ratio'],readouts=readouts,margins=margins,E=effect,raw_loss=raw)
    ordered=[out[r['case_id']] for r in material];write_rows(D/'case_results.jsonl',ordered)
    counts={}
    for split in ('discovery','holdout','all'):
        rr=[r for r in ordered if split=='all' or r['split']==split]
        sure=[r for r in rr if r['admitted']];v=np.array([r['E'] for r in sure]);nonzero=v[v!=0]
        vals=dict(total=len(rr),has_cont=sum(bool(r['native']) for r in rr),A=sum(bool(r['A']) for r in rr),R=sum(bool(r['R']) for r in rr),
            lookup=sum(bool(r['human']) for r in rr),both=sum(bool(r['A'] and r['R']) for r in rr),ref_identity=sum(bool(r['R'] and r['identity']) for r in rr),lexical=sum(r['lexical_discordance'] for r in rr),
            matched_both=sum(bool(r['identity'] and r['A'] and r['R']) for r in rr),same=sum(bool(r['A'] and r['A']==r['R']) for r in rr),admitted=len(sure),nonzero=len(nonzero),
            no_cont_with_R=sum(bool(r['R'] and not r['native']) for r in rr),positive=int(sum(v>0)),negative=int(sum(v<0)),zero=int(sum(v==0)),
            max_if_all_unresolved_answers_differ=sum(bool(r['R'] and (not r['A'] or r['A']!=r['R'])) for r in rr),
            descriptions=dict(Counter(x for r in rr for x in r['reasons'])),mean=float(v.mean()) if len(v) else None,
            raw_mean=float(np.mean([r['raw_loss'] for r in sure])) if sure else None,passed_capacity=bool(len(nonzero)>=18),inference=None)
        if split!='all' and len(nonzero)>=18:
            draws=np.random.default_rng(3257).choice(v,(50000,len(v)),replace=True).mean(1)
            vals['inference']=dict(p=float(binomtest(sum(nonzero>0),len(nonzero),.5).pvalue),ci=np.quantile(draws,[.0025,.9975]).tolist())
        counts[split]=vals
    decision='insufficient'
    if all(counts[s]['inference'] for s in ('discovery','holdout')):
        tests=[counts[s]['inference'] for s in ('discovery','holdout')];ps=sorted(v['p'] for v in tests)
        sign=[np.sign(counts[s]['mean']) for s in ('discovery','holdout')]
        decision='unresolved'
        if ps[0]<=.025 and ps[1]<=.05 and sign[0]==sign[1] and all(v['ci'][0]*sign[0]>0 and v['ci'][1]*sign[0]>0 for v in tests) and all(counts[s]['raw_mean']*sign[0]>0 for s in ('discovery','holdout')):
            decision='reinforces_A' if sign[0]>0 else 'reinforces_R'
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],counts=counts,decision=decision,choices=choices,colours=COLORS))
    with (D/'output.log').open('a',encoding='utf8') as f:
        print('Frozen rules and selected A/R before treated vocabulary analysis.',file=f);print(json.dumps(counts,ensure_ascii=False),file=f)
    print(json.dumps(counts,ensure_ascii=False))

