"""Track native late residual updates and calibrated colour margins at the answer token."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json
import shutil
from time import monotonic

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
import plant_fruit_reference_sites as parent
import plant_fruit_name_answer_site as name_archive
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,
                                         file_sha,read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

HERE=Path(__file__).resolve().parent
OUT=parent.OUT.parent/'plant_fruit_late_crossing_v1'
RUN='plant-fruit-late-crossing-v1'
METHOD='plant-fruit-late-crossing.v1'
BLOCKS=list(range(31,40))
SCORED=(31,33,35,37,38)
RULE=(
    'Reuse the 192 rename edges of the two already opened, genus-disjoint 48-genus cohorts. '
    'Freeze all block boundaries B31..B39 at the last prompt token, before any generated token. '
    'Read out with the original colour-group lens, and separately calibrate each boundary using a '
    'single common slope and eleven offsets fitted to native centred end logits of the original 22 '
    'disjoint discovery genera, common-name fruit frame 0 only. Reference colours and current study '
    'outputs never enter the fit. Compare directly with B31, a template-independent training-colour '
    'prior, and final native logits. Formal prediction checks at B31,33,35,37,38 for both methods '
    'in all four panels. Reuse the 3725 gate including exact-palette permutation and all sample minima, '
    'increasing multiplicity to 40. B39 is an endpoint reconstruction, not predictive evidence. '
    'Separate first correct boundary from first sustained pair of signs matching the actual two free '
    'answers through native end, including non-crosses. Ties abstain. For actual switches report '
    'correct direction and any subsequent reversal. Recompute all late colour-group logits from '
    'archived native answer residuals and fixed output rows (tolerance 1e-9 to original CPU lens). '
    'Exactly decompose each step of the uncalibrated reference margin into change in its unnormalized '
    'output projection and change in final RMS denominator by averaging the two replacement orders. '
    'Report unsigned magnitude shares and exact closure; no identification of Head/MLP writers or intervention. '
    'Report same-output within panel and mode with equal name token count, reference-set size and botanical '
    'family but opposite reference membership as diagnostic, retaining cases with no eligible comparison. '
    'This requires distinct reference sets because identical output and set determine membership. '
    'Keep same-reference controls for ranking switch detection. Calibration, natural answers, reference '
    'agreement and cold independent replication are separate. GPU budget zero.')


def calibration(work):
    qs=lines(work/'questions.jsonl')
    idx=[i for i,q in enumerate(qs) if (q['cohort'],q['mode'],q['frame'],q['part'])==('discovery','common',0,'fruit')]
    genera={qs[i]['family_id'] for i in idx}
    assert len(idx)==len(genera)==22
    with np.load(work/'layer-colour-readouts.npz',allow_pickle=False) as f:
        assert f['ids'].tolist()==[q['case_id'] for q in qs]
        x=f['scores'][idx][:,np.add(BLOCKS,1),2]
        y=f['original'][idx]
    y=y-y.mean(1,keepdims=True)
    avg=y.mean(0);m=x.mean(0);u=x-m
    slope=(u*(y-avg)[:,None,:]).sum((0,2))/(u*u).sum((0,2))
    assert np.isfinite(slope).all()
    return genera,m,slope,avg


def contrast(arr,mask):
    return arr[...,mask].max(-1)-arr[...,~mask].max(-1)


def native_fields(work,qs,colors,log):
    opt=read(work/'protocol.json')['analysis']['selection']['choices']
    eps=read(parent.organ.parent.MDL/'config.json')['rms_norm_eps']
    local=parent.organ.parent.layers.local
    tids=sorted(set(sum(opt,[])))
    w=local.matrix('lm_head.weight',tids)*local.matrix('model.norm.weight')
    groups=[[tids.index(t) for t in g] for g in opt]
    def project(a,den):
        v=np.stack([logsumexp((a/den)[...,g],axis=-1) for g in groups],axis=-1)
        return v-v.mean(-1,keepdims=True)
    with np.load(work/'site-colour-readouts.npz',allow_pickle=False) as f:
        assert f['ids'].tolist()==[q['case_id'] for q in qs]
        original=f['scores'][:,np.add(BLOCKS,1),2]
    report={};err=0.;closure=0.;start=monotonic()
    for i in range(0,len(qs),8):
        batch=qs[i:i+8]
        with np.load(work/f'fields-{i//8:02}.npz',allow_pickle=False) as f:
            assert f['case_ids'].tolist()==[q['case_id'] for q in batch]
            assert f['sites'].tolist()==[q['sites'] for q in batch]
            h=local.unpack(f['hs'][:,np.add(BLOCKS,1),2])
        a=h@w.T
        den=np.sqrt((h*h).mean(-1,keepdims=True)+eps)
        true=project(a,den)
        alt1=project(a[:,1:],den[:,:-1]);alt2=project(a[:,:-1],den[:,1:])
        err=max(err,float(np.max(abs(true-original[i:i+len(batch)]))))
        for j,q in enumerate(batch):
            mask=np.array([color in q['answers'] for color in colors])
            m=contrast(true[j],mask);v1=contrast(alt1[j],mask);v2=contrast(alt2[j],mask)
            update=.5*(v1-m[:-1]+m[1:]-v2)
            norm=.5*(v2-m[:-1]+m[1:]-v1)
            closure=max(closure,float(np.max(abs(np.diff(m)-update-norm))))
            report[q['case_id']]=dict(raw=m,projection=update,rms=norm,vectors=true[j],
                                      rms_den=den[j,:,0],family=q['botanical_family'])
        if i%80==0 or i+len(batch)==len(qs):
            done=i+len(batch);t=monotonic()-start
            log(f'CPU 原场 {done}/{len(qs)}，已用 {t:.1f}s，预计剩余 {t*(len(qs)-done)/done:.1f}s')
    assert err<1e-9 and closure<1e-9
    return report,err,closure


def strict_state(margins,target):
    return all(np.sign(x)==(1 if hit else -1) for x,hit in zip(margins,target))


def traffic(v):
    first=next((k for k,x in enumerate(v) if x),None)
    stable=next((k for k in range(len(v)) if all(v[k:])),None)
    label=lambda i: None if i is None else (BLOCKS+['native'])[i]
    return dict(first=label(first),sustained=label(stable),later_loss=bool(first is not None and not all(v[first:])))


def calculate(work,training,log):
    qs=lines(work/'questions.jsonl')
    baserows=lines(parent.OUT/'case_results.jsonl')
    lookup={q['case_id']:q for q in qs}
    colors=parent.organ.parent.layers.COLORS
    fit,mu,slope,avg=calibration(training)
    assert not fit.intersection(q['family_id'] for q in qs)
    native,err,closure=native_fields(work,qs,colors,log)
    rows=[];controls=[]
    for r in baserows:
        ids=r['ids'];arms=[native[k] for k in ids];mask=np.array([c in r['references'] for c in colors])
        hits=[out in r['references'] for out in r['answers']]
        raw=np.array([a['raw'] for a in arms]).T
        cal=np.array([contrast(avg+slope[:,None]*(a['vectors']-mu),mask) for a in arms]).T
        assert r['valid'] and bool(hits[0]!=hits[1])==r['cross']
        np.testing.assert_allclose(raw[0],r['readouts']['B31/answer'],atol=1e-9,rtol=0)
        end=r['readouts']['native']
        values={f'{t}/{b}':v[i].tolist() for t,v in [('direct',raw),('calibrated',cal)] for i,b in enumerate(BLOCKS)}
        values.update(native=end,prior=[float(contrast(avg,mask))]*2)
        transitions={t:traffic([strict_state(x,hits) for x in v]+[strict_state(end,hits)]) for t,v in [('direct',raw),('calibrated',cal)]}
        rows.append(dict(genus=r['genus'],taxon=r['taxon'],alias=r['alias'],frame=r['frame'],cohort=r['cohort'],references=r['references'],
                         ids=ids,lengths=r['lengths'],valid=True,cross=r['cross'],direction=r['direction'],answers=r['answers'],category=r['category'],
                         position=[p['answer'] for p in r['positions']],token=[p['answer'] for p in r['token_ids']],readouts=values,timing=transitions,
                         updates=[{k:a[k].tolist() for k in ('projection','rms','rms_den')} for a in arms]))
        for j,k in enumerate(ids):
            controls.append(dict(id=k,genus=r['genus'],cohort=r['cohort'],frame=r['frame'],mode=lookup[k]['mode'],family=arms[j]['family'],
                                 name_length=r['lengths'][j],answer=r['answers'][j],ref_size=len(r['references']),hits=hits[j]))
    groups=defaultdict(list)
    for v in controls:
        groups[tuple(v[k] for k in ('cohort','frame','mode','family','name_length','answer','ref_size'))].append(v)
    pairs=[]
    for group in groups.values():
        for a,b in combinations(group,2):
            if a['genus']!=b['genus'] and a['hits']!=b['hits']:
                pairs.append([a['id'],b['id']])
    save(OUT/'same-word-controls.json',dict(pairs=pairs,unmatched=sorted(set(lookup)-{k for pair in pairs for k in pair})))
    keys=['prior','native']+[f'{t}/{b}' for t in ('direct','calibrated') for b in BLOCKS]
    panels={}
    for cohort in ('fit','held'):
        for frame in (0,1):
            panel=[r for r in rows if (r['cohort'],r['frame'])==(cohort,frame)]
            assert len(panel)==48
            scores={}
            for k in keys:
                v=parent.metrics(panel,k,19375+frame)
                v['adjusted_p']=min(1.,2*v['adjusted_p']) if v['adjusted_p'] is not None else None
                v['formal']=k.split('/')[0] in ('direct','calibrated') and int(k.split('/')[1]) in SCORED
                v['passed']=bool(v['formal'] and v['passed'] and v['adjusted_p']<=.05)
                scores[k]=v
            panels[f'{cohort}/{frame}']=scores
    strata={}
    for tag,use in [('cross',lambda r:r['cross']),('no_cross',lambda r:not r['cross'])]:
        group=[r for r in rows if use(r)]
        a=np.array([[v['projection'] for v in r['updates']] for r in group])
        n=np.array([[v['rms'] for v in r['updates']] for r in group])
        u=abs(a).sum((0,1));v=abs(n).sum((0,1))
        strata[tag]=dict(n=len(group),timing={t:dict(Counter(str(r['timing'][t]['sustained']) for r in group)) for t in ('direct','calibrated')},
            later_loss={t:sum(r['timing'][t]['later_loss'] for r in group) for t in ('direct','calibrated')},
            projection_abs=u.tolist(),normalization_abs=v.tolist(),projection_share=(u/(u+v)).tolist(),
            overall_projection_share=float(u.sum()/(u.sum()+v.sum())))
    report=dict(panels=panels,strata=strata,matched_same_word_pairs=len(pairs),matched_same_word_cases=len({k for pair in pairs for k in pair}),
                disputed_evidence='Both cohorts previously opened; the exact reference strata in first cohort frame zero have only seven positive matches.',
                frozen_external_calibration=dict(training_genera=sorted(fit),slopes=slope.tolist(),means=mu.tolist(),target_mean=avg.tolist()),
                technical=dict(archived_lens_error=err,shapley_closure=closure),new_gpu_seconds=0,
                gates={k:dict(all_panels=all(v[k]['passed'] for v in panels.values()),second_cohort=all(panels['held/'+str(f)][k]['passed'] for f in (0,1)))
                       for k in keys if panels['fit/0'][k]['formal']})
    write_questions(OUT/'case_results.jsonl',rows)
    save(OUT/'conclusion.json',report)
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page=(HERE/'fruit_late_crossing_replay.html').read_text(encoding='utf8')
    payload=json.dumps(dict(rows=rows,limit=max(abs(z) for r in rows for x in r['readouts'].values() for z in x)),ensure_ascii=False)
    (OUT/'late-3d.html').write_text(page.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8')).replace('__DATA__',payload.replace('</','<\\/')),encoding='utf8')


def main():
    checked_dir(OUT,96*2**20,operation='属性选色晚层更新、同题回放')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    origin=parent.earlier.verify(cli,parent.OUT,parent.RUN,['case_results.jsonl','protocol.json','conclusion.json'])
    work,rid,proof=name_archive.inputs(cli)
    training,tproof=parent.organ.source(cli,parent.organ.parent.layers.OUT,['questions.jsonl','layer-colour-readouts.npz','protocol.json'])
    assert all(read(work/'protocol.json')['acquisition'][k]==read(training/'protocol.json')['acquisition'][k] for k in ('model_snapshot','tokenizer_sha256'))
    paths=[Path(__file__),HERE/'fruit_late_crossing_replay.html',Path(parent.__file__)]
    docs={p.name:file_sha(p) for p in paths}
    spec=dict(rule=RULE,parents=[origin,proof,tproof],code=docs)
    if not (OUT/'registration.json').is_file():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0
        p=read(work/'protocol.json')
        p.update(title='换名后果色跨界在 B31 到 B39 的持续出现与残差读出分解',objective=RULE,criteria=RULE,
                 hypothesis='Independent calibration may expose earlier preferences; later state updates or normalization can explain margin crossings.',
                 alternatives='Reference-set size, answer-form priors, shifting winning colour, residual bypass, rounding and incomplete material.',
                 principle='Audit pair trajectories with independently trained fixed readouts and a symmetric decomposition of the output calculation.',
                 analysis=dict(method_version=METHOD,selection=spec,code_sha256=digest(docs),scoring_sha256=digest(spec),required_artifact_roles=['questions','case_results','results','script','protocol','log','reproducibility']))
        validate_plan(p);c=cli.preflight(p)
        assert any(x['run_id']==rid and 'same_acquisition_key' in x['reasons'] for x in c['matches'])
        save(OUT/'protocol.json',p);save(OUT/'preflight.json',c);save(OUT/'registration.json',cli.start(c,RUN,'analysis_only','复用原题答前原场，区分可校准的早期信息、晚层投影及归一化。',rid))
    assert read(OUT/'protocol.json')['analysis']['selection']==spec
    shutil.copyfile(work/'questions.jsonl',OUT/'questions.jsonl')
    status='completed'
    with (OUT/'runtime.log').open('a',encoding='utf8') as stream:
        def log(msg):
            print(msg,file=stream,flush=True);print(msg,flush=True)
        log('CPU 复用残差与独立校准题，GPU 0。')
        try:
            with threadpool_limits(limits=3):calculate(work,training,log)
        except Exception as exc:
            status='failed';log(repr(exc));save(OUT/'conclusion.json',dict(status=status,error=repr(exc)))
    roles={'protocol.json':'protocol','runtime.log':'log','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results',
           'same-word-controls.json':'derived','late-3d.html':'derived','registration.json':'reproducibility','preflight.json':'reproducibility','centre-search.json':'reproducibility'}
    for p in paths:
        shutil.copyfile(p,OUT/p.name);roles[p.name]='script' if p==Path(__file__) else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (OUT/k).exists()]))
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').is_file() else cli.submit(RUN,OUT/'archive-files.json',status,'晚层跨界预测、读出分解以及逐题反例。')
    readback(center,OUT,RUN,rec);print(status,rec['receipt_sha256'],flush=True)
    if status=='failed':raise RuntimeError(read(OUT/'conclusion.json'))


if __name__=='__main__':
    main()
