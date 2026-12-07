"""Trace a rename-induced crossing of the fruit reference set at three native readout sites."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import plant_alias_reference_switch as earlier
import plant_fruit_name_signal as names
import plant_organ_window_updates as organ
from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest, file_sha,
    read, readback, save, validate_plan, write_questions,
)
from white_source_shape_field_preflight import lines

HERE = Path(__file__).resolve().parent
OUT = earlier.OUT.parent / 'plant_fruit_reference_sites_v1'
RUN = 'plant-fruit-reference-sites-v1'
METHOD = 'plant-fruit-reference-sites.v1'
BLOCKS = (24,31)
RULE = ('Two original open, disjoint sets of 48 plant genera, two frames, no fitting and no GPU. '
        'Use actual first complete free answers and identical reference sets for both names. Compare raw '
        'RMSNorm/unembedding colour readouts after B24 and B31 at last name, actual fruit token (old cohort only), '
        'and last prompt token. Include before-name and final native logits as diagnostic controls. '
        'For each alias compute M=max(in-reference) minus max(outside), predict a switch if product of '
        'margins is negative, direction from the two signs. Rank switch strength by negative product. '
        'Report all rows including same or changed answers inside/outside; only complete valid pairs '
        'for metrics. No reference enters model inputs. This oracle-scored question is whether a '
        'known botanical boundary is readable, not an open-world predictor of colour. '
        'Separately for each frame/cohort require 48 complete pairs, >=8 switches and >=8 nonswitches, '
        'direction-correct switch recall >=.50, specificity >=.65, and exact-reference-set stratified '
        'AUC >=.65 on >=8 switch and >=8 nonswitch genera in informative strata, with one-sided '
        'within-palette permutations (4999, p times 20 <=.05). Require both frames and both cohorts for '
        'a replicated site; missing second-cohort fruit site cannot confirm. Compare matched length '
        'subsets descriptively; directly measure pre-name, batch/repeat and native endpoint controls. '
        'Fixed blocks cannot establish earliest encoding or identify a causal neuron.')


def margin(scores, refs, colors):
    keep=np.array([c in refs for c in colors])
    assert keep.any() and not keep.all()
    return float(np.max(scores[keep])-np.max(scores[~keep]))


def metrics(rows, site, seed):
    available=[r for r in rows if site in r['readouts'] and r['valid']]
    if not available:
        return dict(status='unmeasured',passed=False)
    y=np.array([r['cross'] for r in available],bool)
    directions=np.array([r['direction'] for r in available])
    m=np.array([r['readouts'][site] for r in available])
    pred=(m[:,0]*m[:,1])<0
    strength=-(m[:,0]*m[:,1])
    n1,n0=int(y.sum()),int((~y).sum())
    correct=int(np.sum(y & pred & (np.sign(m[:,0])==directions)))
    tn=int(np.sum(~pred & ~y))
    groups=defaultdict(list)
    for i,r in enumerate(available):
        groups[tuple(r['references'])].append(i)
    rng=np.random.default_rng(seed)
    null=np.zeros(4999); wins=0.;weight=0;seen=[0,0]
    for group in groups.values():
        ids=np.array(group)
        a=int(y[ids].sum());b=len(ids)-a
        if min(a,b)==0:
            continue
        ranks=rankdata(strength[ids])
        offset=a*(a+1)/2
        wins+=float(ranks[y[ids]].sum()-offset)
        idx=rng.random((4999,len(ids))).argsort(axis=1)[:,:a]
        null+=ranks[idx].sum(1)-offset
        weight+=a*b
        seen[0]+=a;seen[1]+=b
    auc=wins/weight if weight else None
    adjusted=min(1.,20*(1+int((null>=wins-1e-9).sum()))/5000) if weight else None
    passed=bool(len(available)==48 and min(n1,n0,*seen)>=8 and correct/n1>=.50 and tn/n0>=.65
                and auc is not None and auc>=.65 and adjusted<=.05)
    return dict(status='scored',n=len(available),positive=n1,negative=n0,true_positive=int(sum(pred & y)),
                direction_correct=correct,true_negative=tn,false_positive=int(sum(pred & ~y)),predicted_ties=int(np.any(m==0,1).sum()),
                strata_support=seen,rank_comparisons=weight,stratified_auc=auc,adjusted_p=adjusted,passed=passed)


def get_organ(work,log):
    qs=lines(work/'questions.jsonl')
    choices=read(work/'protocol.json')['analysis']['selection']['choices']
    tokens=sorted(set(sum(choices,[])))
    local=organ.parent.layers.local
    w=local.matrix('lm_head.weight',tokens)*local.matrix('model.norm.weight')
    eps=read(organ.parent.MDL/'config.json')['rms_norm_eps']
    groups=[[tokens.index(t) for t in g] for g in choices]
    table={}
    error=0
    start=monotonic()
    with np.load(work/'answer-readouts.npz',allow_pickle=False) as f:
        assert f['ids'].tolist()==[q['case_id'] for q in qs]
        archived=f['scores'][:,np.add(BLOCKS,1)]
    for i in range(0,len(qs),8):
        batch=qs[i:i+8]
        with np.load(work/f'fields-{i//8:02}.npz',allow_pickle=False) as f:
            assert f['case_ids'].tolist()==[q['case_id'] for q in batch]
            assert f['sites'].tolist()==[q['sites'] for q in batch]
            x=local.unpack(f['hs'][:,np.add(BLOCKS,1),1:3])
        z=(x@w.T)/np.sqrt((x*x).mean(-1,keepdims=True)+eps)
        vs=np.stack([logsumexp(z[...,g],axis=-1) for g in groups],axis=-1)
        vs-=vs.mean(-1,keepdims=True)
        error=max(error,float(abs(vs[:,:,1]-archived[i:i+len(batch)]).max()))
        for j,q in enumerate(batch):
            if q['part']=='fruit' and q['cohort']=='new':
                table[q['case_id']]=(q,vs[j])
        if i%80==0 or i+len(batch)==len(qs):
            dt=monotonic()-start
            log(f'CPU 原场 {i+len(batch)}/{len(qs)}，已用 {dt:.1f}s，预计剩余 {dt*(len(qs)-i-len(batch))/(i+len(batch)):.1f}s')
    assert error<1e-9 and len(table)==192
    return table,error


def calculate(work,cue,log):
    colors=organ.parent.layers.COLORS
    qs=lines(work/'questions.jsonl')
    res=lines(work/'case_results.jsonl')
    assert [q['case_id'] for q in qs]==[r['case_id'] for r in res]
    with np.load(work/'site-colour-readouts.npz',allow_pickle=False) as f:
        assert f['ids'].tolist()==[q['case_id'] for q in qs]
        lens=f['scores'][:,np.add(BLOCKS,1)]
    cue_rows,err=get_organ(cue,log)
    previous={(r['genus'],r['frame']):r for r in lines(earlier.OUT/'case_results.jsonl') if r['organ']=='fruit'}
    items={}; repeat=[]
    for q,r,arr in zip(qs,res,lens):
        sites={};pos=dict(before_name=q['sites'][0],name=q['sites'][1],answer=q['sites'][2])
        for j,b in enumerate(BLOCKS):
            for k,label in enumerate(('before_name','name','answer')):
                sites[f'B{b}/{label}']=arr[j,k]
        if q['cohort']=='fit':
            other,vals=cue_rows[q['case_id']]
            assert other['actual_input']==q['actual_input'] and other['input_ids']==q['input_ids'] and other['gbif']==q['gbif']
            pos['fruit']=other['sites'][1]
            repeat.append(float(abs(vals[:,1]-arr[:,2]).max()))
            for j,b in enumerate(BLOCKS):
                sites[f'B{b}/fruit']=vals[j,0]
        pos['native']=pos['answer']
        native=np.asarray(r['scores'])
        sites['native']=native-native.mean()
        items[q['family_id'],q['mode'],q['frame']]=dict(q=q,r=r,sites=sites,pos=pos,length=len(q['span']))
    rows=[];cohorts={}
    for g in sorted({k[0] for k in items}):
        for frame in (0,1):
            a,b=[items[g,m,frame] for m in ('common','latin')]
            q=a['q']
            assert q['gbif']==b['q']['gbif'] and set(q['answers'])==set(b['q']['answers']) and q['cohort']==b['q']['cohort']
            refs=sorted(set(q['answers']))
            form=[a,b]
            assert q['input_ids'][:a['pos']['before_name']+1]==b['q']['input_ids'][:b['pos']['before_name']+1]
            answers=[earlier.parent.canonical(e['r']['output']) for e in form]
            hits=[ans in refs for ans in answers]
            valid=all(e['r']['valid'] and e['r']['eos'] and ans in colors for e,ans in zip(form,answers))
            cohort=q['cohort'];cohorts[g]=cohort
            if cohort=='fit':
                old=previous[g,frame]
                assert answers==old['answers'] and hits==old['hits'] and refs==old['references']
            levels={k:[margin(e['sites'][k],refs,colors) for e in form] for k in a['sites']}
            category=('common_only' if hits[0] else 'latin_only') if hits[0]!=hits[1] else (
                     ('same_' if answers[0]==answers[1] else 'changed_')+('inside' if hits[0] else 'outside'))
            rows.append(dict(genus=g,cohort=cohort,frame=frame,taxon=q['noun'],alias=q['alias'],gbif=q['gbif'],
                            ids=[e['q']['case_id'] for e in form],references=refs,answers=answers,valid=bool(valid),
                            cross=hits[0]!=hits[1],category=category,direction=int(hits[0])-int(hits[1]),
                            lengths=[e['length'] for e in form],positions=[e['pos'] for e in form],
                            token_ids=[{k:e['q']['input_ids'][p] for k,p in e['pos'].items()} for e in form],
                            readouts=levels,missing=[] if cohort=='fit' else ['fruit: native organ token not captured in second cohort']))
    assert Counter(cohorts.values())=={'fit':48,'held':48} and len(rows)==192
    sites=['native']+[f'B{b}/{s}' for b in BLOCKS for s in ('before_name','name','fruit','answer')]
    summary={}
    for cohort in ('fit','held'):
        for frame in (0,1):
            panel=[r for r in rows if (r['cohort'],r['frame'])==(cohort,frame)]
            assert len(panel)==48 and len({r['genus'] for r in panel})==48
            summary[f'{cohort}/{frame}']=dict(outcomes=dict(Counter(r['category'] if r['valid'] else 'invalid' for r in panel)),
                sites={s:metrics(panel,s,19375+frame) for s in sites},
                equal_length={s:metrics([r for r in panel if r['lengths'][0]==r['lengths'][1]],s,19375+frame) for s in sites})
    decision={s:all(v['sites'][s]['passed'] for v in summary.values()) for s in sites if s.endswith(('/name','/answer'))}
    write_questions(OUT/'case_results.jsonl',rows)
    save(OUT/'conclusion.json',dict(genera=len(cohorts),paired_rows=len(rows),panels=summary,replication=decision,
        cue_answer_reproduction_error=err,recapture_answer_max=max(repeat),recapture_answer_median=float(np.median(repeat)),
        replicate_cue_available=False,new_gpu_seconds=0))
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=(HERE/'fruit_reference_sites_replay.html').read_text(encoding='utf8')
    payload=json.dumps(dict(rows=rows,limit=max(abs(x) for r in rows for p in r['readouts'].values() for x in p)),ensure_ascii=False)
    html=template.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    (OUT/'sites-3d.html').write_text(html.replace('__DATA__',payload.replace('</','<\\/')),encoding='utf8')


def main():
    checked_dir(OUT,96*2**20,operation='果色原场换名与资料边界三位置')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    origin=earlier.verify(cli,earlier.OUT,earlier.RUN,['questions.jsonl','case_results.jsonl','conclusion.json','protocol.json'])
    work,nproof=organ.source(cli,names.OUT,['questions.jsonl','site-colour-readouts.npz','protocol.json','case_results.jsonl'])
    cue,cproof=organ.source(cli,organ.parent.OUT,['questions.jsonl','answer-readouts.npz','protocol.json'],shards=True)
    assert all(read(work/'protocol.json')['acquisition'][k]==read(cue/'protocol.json')['acquisition'][k] for k in ('model_snapshot','tokenizer_sha256'))
    paths=[Path(__file__),HERE/'fruit_reference_sites_replay.html']
    deps={p.name:file_sha(p) for p in paths}
    spec=dict(rule=RULE,source=[origin,nproof,cproof],code=deps)
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0
        p=read(work/'protocol.json')
        p.update(title='物名、实际果词和答词前能否预示换名后跨出资料色集合',objective=RULE,criteria=RULE,
                 principle='Compare two names within a fruit question and permute only among equal reference sets in the same frame.',
                 hypothesis='An earlier margin may discriminate name-induced reference switches across both cohorts.',
                 alternatives='Reference palette, lexical spelling, token length, position and language-form priors.',
                 analysis=dict(method_version=METHOD,selection=spec,code_sha256=digest(deps),scoring_sha256=digest(spec),
                               required_artifact_roles=['questions','case_results','results','script','protocol','log','reproducibility']))
        validate_plan(p)
        check=cli.preflight(p)
        assert any(x['run_id']==nproof['run'] and 'same_acquisition_key' in x['reasons'] for x in check['matches'])
        save(OUT/'protocol.json',p);save(OUT/'preflight.json',check)
        save(OUT/'registration.json',cli.start(check,RUN,'analysis_only','复用两个互斥属组，逐器官配对预测资料色边界转换。',nproof['run']))
    assert read(OUT/'protocol.json')['analysis']['selection']==spec
    shutil.copyfile(work/'questions.jsonl',OUT/'questions.jsonl')
    status='completed'
    with (OUT/'runtime.log').open('a',encoding='utf8') as f:
        def log(x):
            print(x,file=f,flush=True);print(x,flush=True)
        log('CPU 复用原场开始；GPU 用时 0。')
        try:
            with threadpool_limits(limits=3):
                calculate(work,cue,log)
        except Exception as exc:
            status='failed';log(repr(exc));save(OUT/'conclusion.json',dict(status=status,error=repr(exc)))
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','sites-3d.html':'derived','protocol.json':'protocol',
           'conclusion.json':'results','runtime.log':'log','centre-search.json':'reproducibility','preflight.json':'reproducibility',
           'registration.json':'reproducibility'}
    for p in paths:
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p.suffix=='.py' else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in files.items() if (OUT/k).exists()]))
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').is_file() else cli.submit(RUN,OUT/'archive-files.json',status,'果色参照切换逐题原值与缺测。')
    readback(center,OUT,RUN,receipt)
    print(status,receipt['receipt_sha256'],flush=True)
    if status!='completed':
        raise RuntimeError(read(OUT/'conclusion.json'))


if __name__=='__main__':
    main()
