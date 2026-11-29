"""Separate species-name and question-frame contrasts of measured colour updates."""
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from flower_choice_depth import (COLORS, OUT as PARENT, ROOT, RESULT, STEPS, Client,
    checked_dir, digest, file_sha, read, rows, save, validate_plan, write_lines)
from tools.power_analysis import check_phase

OUT=RESULT/'flower_update_factors_v1'
SOURCE=ROOT/read(PARENT/'closeout.json')['work']
ENTRY=ROOT/'tests/gpt5/flower_update_factors.py'
METHOD='flower-paired-name-frame-native-updates.v1'
WHY='在相同原题上区分同句式换真实属名与原物名换问法的逐部件颜色分差更新，量化共同偏色、可复现的名字差和交互，并核算能区分两种机制的独立家族数。'
NAMES=['protocol.json','questions.jsonl','case_results.jsonl','boundary-competition.npz','conclusion.json','validation.json']
RULE=dict(material='196 exposed discovery questions only. Local Qwen3-14B native last prompt position from Phase 3187; reuse eleven spelling-pooled logits of the saved native residuals; CPU only. No new forward, no intervention, no reserved items. 49 disjoint ordered genus pairs sharing species epithet, two same-for-both question frames. Validate token identity outside the replaced genus, equal genus token positions and length within wording. Different frames change the entire wording. Species-name contrast includes lexical form and genus identity. Cannot estimate within-genus species discrimination. Precision float64 on stored float32 values. Storage <=100 MiB.',
    contrast='Primary axis fixed for ALL cases and layers as white minus yellow, selected from earlier reported common outputs. In each native readout s use difference of spelling-pooled logits. d = s(after) - s(before) for each of 80 attention/MLP updates; not a projected parameter contribution. Alphabetically order the two names A,B. Cell order A0,B0,A1,B1. Common C=(a+b+c+d)/4, name N=(a-b+c-d)/4, frame F=(-a-b+c+d)/4, interaction I=(-a+b+c-d)/4. Report RMS over families, identity consistency across wordings up to lexical alternatives, reverse and zero. Additionally per family use documentary colours of A vs B; for equal reference use shared reference versus white, or yellow if white. Reference-restricted scores labelled descriptive; future answers unseen by primary axis.',
    scan='Across 80 boundary updates, per family D0=(A0-B0)/2 and D1=(A1-B1)/2. Score update by sum(D0*D1)/sqrt(sum((D0*D1)^2)), zero if denominator zero. Rank largest, tie earliest. Swap A/B in wording 1 with independent random sign by whole family, shared over 80 updates. Use 9999 sign flips seeded 3188 and max of 80 signed statistics for one-sided multiplicity adjustment, plus-one MC p. Assumes exchangeability under the null; not a randomized intervention. Candidate admission requires adjusted p <=.01, >=26 nonzero pairs, >=.70 same sign among nonzero, median of weaker absolute half-differences across all families >=.125 logit. Same rule for recurring wording differences across both names, using (A1-A0)/2 and (B1-B0)/2, report separately as descriptive control; p is within scan, not pooled across two claims. Store all candidates and failures, not just winners.',
    strata='For each frame report all pairs, different documentary colours vs same, two actual identical vs different outputs, both reference-correct vs any wrong, and weak vs strong by smaller ABS white-yellow margin from BEFORE that update <1 / >=1. Include count, mean and RMS paired contrast and common shift, fraction of reversed direction vs other wording, and signed per-item observations. No causal conclusion or unseen-family prediction. Treat label-based strata as retrospective.',
    gate='To nominate one rule for a future independent confirmation: both scans pass at least one update, and at least 8 distinct discovery families per each of two disjoint native response patterns on the primary axis (two names show opposite pure white/yellow answers consistent across wordings; OR both names share the same pure white/yellow answer in each wording and both switch together). Minimum is a discovery feasibility screen; independent confirmation needs its own power calculation. If either condition fails, no candidate promoted or held-out sample opened. Only 49 independent genus pairs, outputs are single complete words; count other and mixed patterns. When insufficient, seek archived real item panels with sufficient divergent outcomes. For all colours separately tabulate distinct-versus-same identities and directions without claiming white/yellow capacity. No new parameters or reranking of B32 voting.')


def history(token):
    checked_dir(OUT,100*2**20,operation='逐部件名字与问法对照归档查重')
    c=Client(token_file=token)
    hits=[]
    for key,q in [('method',METHOD),('q','问法'),('q','配对更新'),('q','身份'),('q','属名'),('q','颜色分差'),('q','持续领先'),('q','同属异色')]:
        it=c.request('/runs?'+urlencode({key:q,'limit':40}))
        hits.append(dict(query=q,n=it['total'],matches=[{k:r.get(k) for k in ('id','title','reason','state')} for r in it['items']]))
    if hits[0]['n']:raise ValueError('Existing analysis method: consult its archived results')
    ack=read(PARENT/'closeout.json');server=c.request('/runs/'+ack['run']+'/receipt?verify=true')
    assert server['readback_verified'] and not server['missing_core_roles'] and ack['receipt']==server['receipt_sha256']
    hashes={a['name']:a['sha256'] for a in server['artifacts'] if a['name'] in NAMES}
    assert set(hashes)==set(NAMES) and all(file_sha(SOURCE/n)==h for n,h in hashes.items())
    save(OUT/'history.json',dict(search=hits,source=ack['run'],receipt=ack['receipt'],files=hashes,new_validation=WHY))
    print('Central history',[(a['query'],a['n']) for a in hits],'parent files verified',len(hashes),flush=True)


def freeze(token):
    h=read(OUT/'history.json')
    c=Client(token_file=token)
    old=read(SOURCE/'protocol.json');code=file_sha(ENTRY)
    shutil.copyfile(SOURCE/'questions.jsonl',OUT/'questions.jsonl')
    qs=rows(OUT/'questions.jsonl');assert len(qs)==196 and all(r['stage']=='discovery' for r in qs)
    sel=dict(rule=RULE,source=h['source'],history=file_sha(OUT/'history.json'),colors=COLORS,power=check_phase(.35,49,.40))
    p=old|dict(title='同一道植物花色题，哪些逐层更新随物种名字变化，哪些随问法变化？',objective=WHY,
        principle=RULE['contrast'],hypothesis='同一问法内，部分原生更新对配对名字的白黄分差有跨问法一致的方向。',alternatives='名字词形和长度、共同问法偏色、共享更新和名字与问法的交互。',criteria=RULE['scan']+' '+RULE['gate'],
        entrypoint_sha256=code,execution_args=['analyse'],dataset=old['dataset']|dict(id=METHOD,exposure=RULE['material']),
        analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),selection=sel,required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);save(OUT/'protocol.json',p)
    pf=c.preflight(p);save(OUT/'preflight.json',pf)
    assert any(x['run_id']==h['source'] and 'same_acquisition_key' in x['reasons'] for x in pf['matches'])
    if any('same_analysis_key' in x['reasons'] for x in pf['matches']):raise ValueError('Identical registered analysis already exists')
    reg=c.start(pf,'flower-factor-'+digest(p)[:18],'analysis_only',WHY,h['source'])
    save(OUT/'registration.json',reg);shutil.copyfile(ENTRY,OUT/'test.py')
    print('Frozen',reg['id'],flush=True)


def pair_indices(qs):
    families=defaultdict(list)
    for i,q in enumerate(qs):
        families[q['family_id']].append(i)
    keys=sorted(families)
    all_ix=[]
    for f in keys:
        ix=sorted(families[f],key=lambda i:(qs[i]['frame'],qs[i]['noun']))
        assert len(ix)==4
        a,b,c,d=[qs[i] for i in ix]
        assert a['noun']==c['noun'] and b['noun']==d['noun'] and a['noun']!=b['noun']
        assert a['color']==c['color'] and b['color']==d['color']
        assert a['noun'].split()[0]!=b['noun'].split()[0] and a['noun'].split()[1:]==b['noun'].split()[1:]
        for x,y in [(a,b),(c,d)]:
            assert x['frame']==y['frame'] and x['regions'][0]==y['regions'][0]
            k=set(x['regions'][0]);tx=x['input_ids'];ty=y['input_ids']
            assert len(tx)==len(ty) and all(u==v for i,(u,v) in enumerate(zip(tx,ty)) if i not in k)
        all_ix.append(ix)
    assert len(keys)==49 and len({qs[i]['noun'].split()[0] for ix in all_ix for i in ix})==98
    return keys,np.array(all_ix)


def contrasts(x):
    a,b,c,d=x.transpose(1,0,2)
    return np.stack([(a+b+c+d)/4,(a-b+c-d)/4,(-a-b+c+d)/4,(-a+b+c-d)/4],axis=1)


def scan(first,second):
    products=first*second
    norm=np.sqrt((products**2).sum(0));unit=products/np.where(norm>0,norm,1)
    stat=unit.sum(0)
    rng=np.random.default_rng(3188)
    signs=rng.choice([-1.,1.],size=(9999,len(first)))
    maxima=(signs@unit).max(1)
    results=[]
    for k in range(len(stat)):
        p=float((1+np.count_nonzero(maxima>=stat[k]-1e-12))/10000)
        shared=int((products[:,k]>0).sum());opp=int((products[:,k]<0).sum());n=shared+opp
        amplitude=float(np.median(np.minimum(abs(first[:,k]),abs(second[:,k]))))
        results.append(dict(boundary=STEPS[k+1],index=k,rank_score=float(stat[k]),adjusted_p=p,
            same=shared,opposite=opp,tied=len(first)-n,weaker_median=amplitude,
            admitted=bool(n>=26 and shared>=.7*n and amplitude>=.125 and p<=.01)))
    return results


def response_type(words):
    a,b,c,d=words
    if a==c and b==d and a!=b:return 'name'
    if a==b and c==d and a!=c:return 'frame'
    if len(set(words))==1:return 'constant'
    return 'mixed'


def summarize_strata(qs,recs,ix,gaps):
    updates=np.diff(gaps)
    same_ref=np.array([qs[i[0]]['color']==qs[i[1]]['color'] for i in ix])
    strat=[]
    for fr in (0,1):
        j=2*fr
        a,b=updates[:,j],updates[:,j+1]
        D=(a-b)/2;O=(updates[:,2-j]-updates[:,3-j])/2
        weak=np.minimum(abs(gaps[:,j,:-1]),abs(gaps[:,j+1,:-1]))<1
        same_ans=np.array([recs[i[j]]['actual']==recs[i[j+1]]['actual'] for i in ix])
        correct=np.array([all(recs[t]['actual']==qs[t]['color'] for t in i[j:j+2]) for i in ix])
        groups={'all':np.ones(len(ix),bool),'same_reference':same_ref,'different_reference':~same_ref,
            'same_answer':same_ans,'different_answer':~same_ans,'both_correct':correct,'any_wrong':~correct,
            'weak_before':weak,'strong_before':~weak}
        for label,mask in groups.items():
            for k in range(80):
                select=mask if mask.ndim==1 else mask[:,k];n=int(select.sum())
                c=(a[select,k]+b[select,k])/2;v=D[select,k]
                strat.append(dict(frame=fr,group=label,boundary=STEPS[k+1],n=n,
                    name_mean=float(v.mean()) if n else None,name_rms=float(np.sqrt((v*v).mean())) if n else None,
                    common_mean=float(c.mean()) if n else None,common_rms=float(np.sqrt((c*c).mean())) if n else None,
                    opposite=int((v*O[select,k]<0).sum()),zero=int((v*O[select,k]==0).sum())))
    return strat


def analyse():
    from deploy.test_archive_client import runtime_identity
    checked_dir(OUT,100*2**20,operation='归档原场的 CPU 配对分差复算')
    proto=read(OUT/'protocol.json');h=read(OUT/'history.json');reg=read(OUT/'registration.json')
    assert reg['state']=='running' and proto['entrypoint_sha256']==file_sha(ENTRY)
    assert proto['analysis']['selection']['history']==file_sha(OUT/'history.json')
    assert all(file_sha(SOURCE/n)==s for n,s in h['files'].items())
    qs=rows(OUT/'questions.jsonl');recs=rows(SOURCE/'case_results.jsonl')
    assert file_sha(OUT/'questions.jsonl')==h['files']['questions.jsonl']
    ids=[q['case_id'] for q in qs];assert ids==[r['case_id'] for r in recs]
    assert read(SOURCE/'validation.json')['endpoint_bitwise']==len(recs)==196
    with np.load(SOURCE/'boundary-competition.npz',allow_pickle=False) as z:
        assert z['ids'].tolist()==ids and z['steps'].tolist()==STEPS
        pooled=z['pooled'].astype(np.float64)
    assert list(proto['analysis']['selection']['colors'])==list(COLORS)
    keys,ix=pair_indices(qs)
    scores=(pooled[:,:,COLORS.index('white')]-pooled[:,:,COLORS.index('yellow')])[ix]
    values=np.diff(scores);coef=contrasts(values)
    name=scan((values[:,0]-values[:,1])/2,(values[:,2]-values[:,3])/2)
    frame=scan((values[:,2]-values[:,0])/2,(values[:,3]-values[:,1])/2)
    second=[];groups=[];observed=[];ref_labels=[];cases=[];axis_counts=Counter();any_counts=Counter()
    for fam,indices in zip(keys,ix):
        doc=[qs[i]['color'] for i in indices];words=[recs[i]['actual'] for i in indices]
        ab=doc[:2]
        if ab[0]==ab[1]:
            ab[1]='white' if ab[0]!='white' else 'yellow'
        secondary=pooled[indices,:,COLORS.index(ab[0])]-pooled[indices,:,COLORS.index(ab[1])]
        second.append(secondary);ref_labels.append(ab)
        label=response_type(words);any_counts[label]+=1
        axis_label=label if all(w in ('white','yellow') for w in words) else 'outside'
        axis_counts[axis_label]+=1
        groups.append(axis_label);observed.append(words)
        for slot,i in enumerate(indices):
            q=qs[i];r=recs[i]
            cases.append(dict(case_id=q['case_id'],family=fam,slot=slot,name=q['noun'],frame=q['frame'],reference=q['color'],
                actual=r['actual'],answer=r['text'],tokens=r['tokens'],eos=r['eos'],tie=r['endpoint_tie'],
                peer=qs[indices[slot^1]]['noun'],peer_reference=doc[slot^1],peer_answer=words[slot^1],
                documentary_axis=ab,pattern=label,white_yellow_pattern=axis_label,correct=r['actual']==q['color']))
    second=np.array(second);names_ok=[r for r in name if r['admitted']];frames_ok=[r for r in frame if r['admitted']]
    np.savez_compressed(OUT/'paired-updates.npz',ids=ids,indices=ix,families=keys,steps=STEPS,scores=scores,
        changes=values,factors=coef,reference_scores=second,reference_factors=contrasts(np.diff(second)),axes=ref_labels)
    write_lines(OUT/'strata.jsonl',summarize_strata(qs,recs,ix,scores))
    order={k:i for i,k in enumerate(ids)};write_lines(OUT/'case_results.jsonl',sorted(cases,key=lambda r:order[r['case_id']]))
    stats=dict(run=reg['id'],parent=h['source'],cases=len(recs),families=len(keys),updates=80,
        name_scan=name,frame_scan=frame,all_colour_patterns=dict(any_counts),white_yellow_patterns=dict(axis_counts),
        common_colours=COLORS,weak_definition='min absolute white-yellow margin before each update <1',
        same_reference=sum(qs[i[0]]['color']==qs[i[1]]['color'] for i in ix),
        candidate_name=max(names_ok,key=lambda r:r['rank_score']) if names_ok else None,
        candidate_frame=max(frames_ok,key=lambda r:r['rank_score']) if frames_ok else None,
        capacity=axis_counts['name']>=8 and axis_counts['frame']>=8,
        advance=bool(names_ok and frames_ok and axis_counts['name']>=8 and axis_counts['frame']>=8))
    save(OUT/'conclusion.json',stats)
    save(OUT/'reproducibility.json',dict(runtime=runtime_identity(),code=file_sha(ENTRY),files=h['files'],
        source=h['receipt'],gpu_used=False,new_model_forwards=0,seed=3188))
    line=f"CPU analysis completed. {len(keys)} pairs, 80 updates; name/frame candidates {len(names_ok)}/{len(frames_ok)}; white-yellow families {dict(axis_counts)}; advance={stats['advance']}"
    (OUT/'output.log').write_text(line+'\n',encoding='utf8');print(line,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':analyse()
    else:raise ValueError('history, freeze, or analyse')
