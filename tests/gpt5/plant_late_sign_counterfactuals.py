"""Distinguish changing a readout's magnitude from changing its winner or reference side."""
from collections import Counter
from pathlib import Path
from time import monotonic
import json
import shutil

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
import plant_fruit_late_crossing as late
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,
                                         digest,file_sha,read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

HERE=Path(__file__).resolve().parent
OUT=late.OUT.parent/'plant_late_sign_counterfactuals_v1'
METHOD='plant-late-sign-counterfactuals.v1'
RUN='plant-late-sign-counterfactuals-v1'
STATES=('old','projection','denominator','new')
RULE=('Use all 384 previously opened fruit prompts and the same 192 rename pairs, fixed B31 through B39 '
      'at the answer token. Compare four readouts for each adjacent step: old A/D, new A with old D, '
      'old A with new D, and new A/D. A is h times fixed output rows including learned norm gain; '
      'D is the positive final RMS divisor. Check archived endpoint margins, both Shapley terms and '
      'native denominators to 1e-9. Score the side of the botanical reference boundary, 11-group winner, '
      'and exact candidate token winner separately. Near ties (absolute margin <=1e-9) abstain; also '
      'score robustness after excluding endpoint or mixed-cell reference margins within 0.25 logits. '
      'For an observed change, classify whether the new endpoint is reached by projection alone, '
      'denominator alone, both individually, or neither. Nonchanging endpoints may conceal excursions; '
      'count those separately. Count all intermediate denominator-only sign changes under both old and new '
      'numerators; do not extrapolate their absence to general irrelevance. Under fixed A the top individual '
      'token must remain unchanged for positive D. Identify gains/losses of correct pair direction including '
      'no-switch controls, compare four open panels and disclose cohort and frame dependence. Run no new '
      'GPU inference. Evidence describes an algebraic readout calculation only, not causal effects on '
      'free generation. Audit same-prompt original artifact manifests and keys for separable Head, attention '
      'and MLP data. Missing fields are not zero.')


def signed(x):
    return np.where(x>1e-9,1,np.where(x< -1e-9,-1,0))


def category(vals,abstain=0):
    a,p,d,n=vals
    if abstain is not None and abstain in vals:return 'tie'
    if a==n:
        return 'stable_excursion' if p!=a or d!=a else 'stable'
    if p==n and d==n:return 'either_alone'
    if p==n:return 'projection_alone'
    if d==n:return 'denominator_alone'
    return 'joint_only'


def totals(events):
    rules={}
    for key in ('side','colour','top_token'):
        va=[e[key] for e in events]
        rules[key]=dict(Counter(category(v,0 if key=='side' else None) for v in va))
        rules[key+'_denominator_change']=dict(old_A=sum(v[0]!=v[2] for v in va),new_A=sum(v[1]!=v[3] for v in va))
    rules['robust_side']=dict(Counter(category(e['side']) for e in events if min(map(abs,e['margin']))>.25))
    rules['robust_events']=sum(min(map(abs,e['margin']))>.25 for e in events)
    rules['events']=len(events)
    return rules


def native(work,oldrows,log):
    qs=lines(work/'questions.jsonl');opt=read(work/'protocol.json')['analysis']['selection']['choices']
    colors=late.parent.organ.parent.layers.COLORS
    local=late.parent.organ.parent.layers.local
    tokens=sorted(set(sum(opt,[])));groups=[[tokens.index(t) for t in g] for g in opt]
    w=local.matrix('lm_head.weight',tokens)*local.matrix('model.norm.weight')
    eps=read(late.parent.organ.parent.MDL/'config.json')['rms_norm_eps']
    index={cid:(r,j) for r in oldrows for j,cid in enumerate(r['ids'])}
    assert len(index)==len(qs)==384
    outf={};error=0.;origin_keys=set();start=monotonic()
    for offset in range(0,len(qs),8):
        batch=qs[offset:offset+8]
        with np.load(work/f'fields-{offset//8:02}.npz',allow_pickle=False) as f:
            origin_keys.add(tuple(sorted(f.files)))
            assert f['case_ids'].tolist()==[q['case_id'] for q in batch]
            assert f['sites'].tolist()==[q['sites'] for q in batch]
            h=local.unpack(f['hs'][:,32:41,2])
        a=h@w.T
        den=np.sqrt((h*h).mean(-1,keepdims=True)+eps)
        assert np.all(den>0)
        numerators=np.stack([a[:,:-1],a[:,1:],a[:,:-1],a[:,1:]],axis=2)
        denominators=np.stack([den[:,:-1],den[:,:-1],den[:,1:],den[:,1:]],axis=2)
        logits=numerators/denominators
        group_scores=np.stack([logsumexp(logits[...,g],axis=-1) for g in groups],axis=-1)
        group_order=np.sort(group_scores,axis=-1)
        token_order=np.sort(logits,axis=-1)
        for j,q in enumerate(batch):
            cid=q['case_id'];r,arm=index[cid]
            assert r['references']==sorted(set(q['answers'])) and r['position'][arm]==q['sites'][2]
            active=np.array([c in q['answers'] for c in colors])
            m=late.contrast(group_scores[j],active)
            pcomp=(m[:,1]-m[:,0]+m[:,3]-m[:,2])/2
            dcomp=(m[:,2]-m[:,0]+m[:,3]-m[:,1])/2
            endpoints=np.array([r['readouts'][f'direct/{b}'][arm] for b in late.BLOCKS])
            checks=[m[:,0]-endpoints[:-1],m[:,3]-endpoints[1:],pcomp-r['updates'][arm]['projection'],
                    dcomp-r['updates'][arm]['rms'],den[j,:,0]-r['updates'][arm]['rms_den']]
            error=max(error,max(float(abs(x).max()) for x in checks))
            events=[]
            for l,b in enumerate(late.BLOCKS[1:]):
                event=dict(block=b,margin=m[l].tolist(),side=signed(m[l]).tolist(),
                           colour=[colors[i] for i in group_scores[j,l].argmax(-1)],
                           top_token=[tokens[i] for i in logits[j,l].argmax(-1)],
                           group_tie=bool(np.any(group_order[j,l,:,-1]-group_order[j,l,:,-2]<=1e-9)),
                           token_tie=bool(np.any(token_order[j,l,:,-1]-token_order[j,l,:,-2]<=1e-9)))
                # Deterministic argmax preserves the winner even in exact ties under fixed A.
                t=event['top_token'];assert t[0]==t[2] and t[1]==t[3]
                events.append(event)
            outf[cid]=events
        if offset%80==0 or offset+len(batch)==len(qs):
            done=offset+len(batch);dt=monotonic()-start
            log(f'CPU 原场 {done}/{len(qs)}，已用 {dt:.1f}s，预计剩余 {dt*(len(qs)-done)/done:.1f}s')
    assert error<1e-9 and len(origin_keys)==1
    return outf,error,list(next(iter(origin_keys)))


def analyze(work,proof,log):
    old=lines(late.OUT/'case_results.jsonl')
    field,err,data_keys=native(work,old,log)
    rows=[];groups={};pair_stats={}
    for r in old:
        targets=[1 if word in r['references'] else -1 for word in r['answers']]
        arms=[field[cid] for cid in r['ids']]
        steps=[]
        for j,b in enumerate(late.BLOCKS[1:]):
            correct=[all(arms[a][j]['side'][s]==targets[a] for a in (0,1)) for s in range(4)]
            steps.append(dict(block=b,correct=correct,kind=category(correct,None),gain=not correct[0] and correct[3],
                              loss=correct[0] and not correct[3]))
        rows.append({k:r[k] for k in ('ids','taxon','alias','frame','cohort','genus','references','cross','answers','position','token')}|
                    dict(arms=arms,steps=steps))
    for cohort,frame in [('all',None),('fit',0),('fit',1),('held',0),('held',1)]:
        panel=[r for r in rows if frame is None or (r['cohort'],r['frame'])==(cohort,frame)]
        for crossed in (True,False):
            subset=[r for r in panel if r['cross']==crossed]
            name=f'{cohort}/{frame}/{int(crossed)}'
            events=[e for r in subset for a in r['arms'] for e in a]
            groups[name]={str(b):totals([e for e in events if e['block']==b]) for b in late.BLOCKS[1:]}
            groups[name]['all']=totals(events)
            def tally(p):
                return dict(gains=dict(Counter(s['kind'] for s in p if s['gain'])),losses=dict(Counter(s['kind'] for s in p if s['loss'])),
                            excursions=sum(s['kind']=='stable_excursion' for s in p))
            pair_stats[name]={str(b):tally([s for r in subset for s in r['steps'] if s['block']==b]) for b in late.BLOCKS[1:]}
    write_questions(OUT/'case_results.jsonl',rows)
    save(OUT/'conclusion.json',dict(keys=STATES,groups=groups,pairs=pair_stats,parent_reproduction_abs=err,
        prompt_count=len(field),transition_count=len(field)*8,group_sizes=[len(g) for g in read(work/'protocol.json')['analysis']['selection']['choices']],
        tie_events=dict(group=sum(e['group_tie'] for r in rows for a in r['arms'] for e in a),
                        token=sum(e['token_tie'] for r in rows for a in r['arms'] for e in a)),gpu_seconds=0))
    rec=read(work/'protocol.json')['acquisition']['capture']
    save(OUT/'native-inventory.json',dict(run=proof['receipt'],field_keys=data_keys,raw_shards=sum(n.startswith('fields-') for n in proof['files']),
        capture=rec,observed='Native residuals after each block at three positions.',
        missing=['All-token layer input or matching prefix KV','Per-head output before O projection','Post-attention residual before MLP',
                 'MLP gate and up values and down-projected writes'],qualification='Inventory applies to this verified acquisition.'))
    template=(HERE/'fruit_sign_replay.html').read_text(encoding='utf8')
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    data=json.dumps(dict(rows=rows,limit=max(abs(v) for r in rows for a in r['arms'] for e in a for v in e['margin'])),ensure_ascii=False)
    (OUT/'signs-3d.html').write_text(template.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8')).replace('__DATA__',data.replace('</','<\\/')),encoding='utf8')


def main():
    checked_dir(OUT,96*2**20,operation='晚层归一化与投影的四格读数核验')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    origin=late.parent.earlier.verify(cli,late.OUT,late.RUN,['protocol.json','case_results.jsonl','conclusion.json'])
    work,rid,proof=late.name_archive.inputs(cli)
    paths=[Path(__file__),HERE/'fruit_sign_replay.html',Path(late.__file__)]
    deps={p.name:file_sha(p) for p in paths}
    spec=dict(rule=RULE,parents=[origin,proof],files=deps)
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0
        p=read(work/'protocol.json')
        p.update(title='晚层果色读数变号时投影与归一化的四格检验',objective=RULE,criteria=RULE,principle='Read both mixed cells as well as actual endpoints, checking ties and individual token order.',
                 hypothesis='A large scaling contribution can coexist with very few colour-sign flips under changes of denominator alone.',
                 alternatives='Alias-group competition, cancellation, near ties, format and lexical-concept dependence.',
                 analysis=dict(method_version=METHOD,selection=spec,code_sha256=digest(deps),scoring_sha256=digest(spec),required_artifact_roles=['questions','case_results','results','protocol','log','script','reproducibility']))
        validate_plan(p);c=cli.preflight(p);assert any(x['run_id']==rid and 'same_acquisition_key' in x['reasons'] for x in c['matches'])
        save(OUT/'protocol.json',p);save(OUT/'preflight.json',c);save(OUT/'registration.json',cli.start(c,RUN,'analysis_only','复用原场，新增对每次相邻层变号和同题方向恢复的分量核验。',rid))
    assert read(OUT/'protocol.json')['analysis']['selection']==spec
    shutil.copyfile(work/'questions.jsonl',OUT/'questions.jsonl')
    status='completed'
    with (OUT/'runtime.log').open('a',encoding='utf8') as stream:
        def log(s):print(s,file=stream,flush=True);print(s,flush=True)
        log('CPU 核对四种读数及对照。')
        try:
            with threadpool_limits(limits=3):analyze(work,proof,log)
        except Exception as exc:
            status='failed';log(repr(exc));save(OUT/'conclusion.json',dict(status=status,error=repr(exc)))
    roles={'case_results.jsonl':'case_results','questions.jsonl':'questions','protocol.json':'protocol','conclusion.json':'results',
           'native-inventory.json':'reproducibility','signs-3d.html':'derived','runtime.log':'log','registration.json':'reproducibility',
           'preflight.json':'reproducibility','centre-search.json':'reproducibility'}
    for p in paths:
        shutil.copyfile(p,OUT/p.name);roles[p.name]='script' if p==Path(__file__) else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in roles.items() if (OUT/n).is_file()]))
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json',status,'分差和获胜者的四格读数、数值反例及原场粒度。')
    readback(center,OUT,RUN,receipt);print(status,receipt['receipt_sha256'],flush=True)
    if status=='failed':raise RuntimeError(read(OUT/'conclusion.json'))


if __name__=='__main__':
    main()
