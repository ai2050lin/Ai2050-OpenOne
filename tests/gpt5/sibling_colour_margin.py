"""Predict held-family colour contrasts across two archived, unaided name prompts."""
from math import comb
from pathlib import Path
from urllib.parse import urlencode
import json
import shutil
import sys
import numpy as np

from within_class_colour import (ROOT, COLORS, OUT as SIB, SOURCE, Client, checked_dir,
    digest, file_sha, read, rows, save, validate_plan, write_lines)
from sibling_colour_capacity import OUT as CAP

OUT = CAP.parent/'sibling_colour_crossframe_margin_v1'
ENTRY = Path(__file__).resolve()
METHOD = 'qwen-sibling-colour-contrast-cross-wording.v1'
WHY = '在同类非植物的原前缀上首次预报另一问法的十一色连续分差，以家族隔离、等范数近邻错配和实物先验区分物名方向与通用偏色。'
RULE = {
    'scope':'Previously exposed discovery only: exactly the 34 eligible WordNet direct parents and 136 original photo inputs from Phase 3189. Uses no new physical photos or model forwards. Split by SHA256 of fixed salt and direct-parent ID; first 12 families fit gains, remaining 22 evaluate both directions. The original reserve stays sealed. Each parent gives one pair and one vote per direction. This is a new endpoint on known material, not blind collection.',
    'outcome':'Order members ascending by WordNet ID. For each frame form zA-zB from original natural 11 logsumexp scores, remove its coordinate mean. This preserves every pairwise colour logit margin and cancels offsets. Primary target is the actual other-frame vector. Source-frame scores of the same two nouns are available at prediction. No target-frame outputs of test families may enter fit, neighbour selection or prediction.',
    'methods':'Fit nonnegative scalar through origin on 12 calibration families separately per source-to-target direction: scaled own source contrast; training-photo log(1+mass) contrast, centred; null common/wording bias predicts zero. Strong wrong-family control selects calibration source vector of largest absolute cosine with this source vector, oriented to maximize cosine, and rescales to the exact L2 norm of the own prediction. Ties by frozen family order. This controls predicted magnitude; it is not an intervention on the model.',
    'native':'Secondary source-only B39 activation (A: third G/U/A column for four fixed units 8578,720,6346,16269, confirm actual source order by parent script). Fit one orientation-symmetric ridge without intercept, per-feature training RMS, penalty n_train. Compare all baselines and source-score prediction, separately per direction. No new head/MLP selection; absent matched random units and absent physical intervention doses explicitly missing.',
    'gate':'Primary must reduce mean per-family RMSE by at least 0.10 logit against EACH of zero, photo, and equal-norm foil, and beat each in a one-sided exact binomial sign test p<=.05, in BOTH directions. Ties are non-wins. All conditions are jointly required. Secondary B39 must meet the same criteria against all three plus the own-source forecast. Positive verdicts remain retrospective feasibility only. No threshold changes or family substitution. Report worst errors, complete all-family table, signed contribution to contrasts, equal-norm error.',
    'physical':'Score real identity separately using the two independent training-photo modes cA,cB. Among held families with distinct modes, count positive (zA[cA]-zA[cB])-(zB[cA]-zB[cB]) for both frames, as well as negative/discordant/ties. Also evaluate this contrast on the two held-photo fraction vectors. Same-modal controls keep their full responses; the two-mode scalar is undefined. Show results for model, held photos, colour-mode agreement and count of independently clustered families; never equate positive score with exact correctness.',
    'budget':'CPU only, one local analysis, under 96 MiB added storage. With 22 held families, >=16 strict wins has null one-sided p<.05; report its power at .80 and .65 true win probability, under independent fair signs. Report panel tokens, snapshot and parent hashes. No neural norm control is present. Follow-up causal design is conditional on matching model behaviour and donor-source geometry on independent material: same block/token and perturbation path, realized BF16 norm ratio .90–1.10, nonzero effect, rotation and random matched unit group, native restoration and off-target scores. No GPU or whole-network conclusion here.'
}
SOURCES = [(CAP,['questions.jsonl','case_results.jsonl','pairs.jsonl','conclusion.json']),
           (SIB,['discovery-native.npz','case_results.jsonl','questions.jsonl']),
           (SOURCE,['questions.jsonl','case_results.jsonl','protocol.json','test.py'])]


def tail(n, wins, probability=.5):
    return sum(comb(n,k)*probability**k*(1-probability)**(n-k) for k in range(wins,n+1))


def register(token):
    checked_dir(OUT,96*2**20,operation='同类物品跨问法连续分差')
    client=Client(token_file=token)
    near=[]
    for key,value in [('method',METHOD),('q','同类物名'),('q','随机单元'),('q','非植物近类'),('q','连续分差')]:
        got=client.request('/runs?'+urlencode({key:value,'limit':12}))
        near.append(dict(query=value,total=got['total'],ids=[x['id'] for x in got['items']]))
    if near[0]['total']:
        raise ValueError('Method already exists; resume the registered run')
    parents={}
    for folder,names in SOURCES:
        rid=read(folder/'conclusion.json')['run']
        ack=client.request('/runs/'+rid+'/receipt?verify=true')
        assert ack['readback_verified'] and not ack['missing_core_roles']
        hashes={a['name']:a['sha256'] for a in ack['artifacts'] if a['name'] in names}
        assert set(hashes)==set(names) and all(file_sha(folder/k)==v for k,v in hashes.items())
        parents[folder.name]=dict(id=rid,receipt=ack['receipt_sha256'],files=hashes)
    save(OUT/'history.json',dict(queries=near,parents=parents,new_validation=WHY))
    qs=[q for q in rows(CAP/'questions.jsonl') if q['panel']=='photo']
    families={r['pair'] for r in rows(CAP/'pairs.jsonl') if r['panel']=='photo'}
    order=sorted(families,key=lambda fam:digest(['sibling-margin-calibration-1',fam]))
    assert len(order)==34 and len(qs)==136
    split=dict(calibration=order[:12],evaluation=order[12:])
    write_lines(OUT/'questions.jsonl',qs)
    save(OUT/'material.json',dict(split=split,colours=COLORS,
         n_required_wins=16,p_null=tail(22,16),power_at_80=tail(22,16,.8),power_at_65=tail(22,16,.65)))
    old=read(SIB/'protocol.json'); sha=file_sha(OUT/'questions.jsonl'); code=file_sha(ENTRY)
    sel=dict(rules=RULE,history=file_sha(OUT/'history.json'),material=file_sha(OUT/'material.json'))
    plan=old|dict(title='物名造成的十一色分差能否跨问法预报？同类非植物家族、近邻等幅方向与末层四单元',
        objective=WHY,principle=RULE['outcome'],criteria=RULE['gate'],hypothesis='同一物对在另一问法的竞争方向，比等幅强错配及照片先验更能预报真实分差。',
        alternatives='通用偏色、同类近邻、相同变化强度、物名形式或照片统计已足以预报。',
        entrypoint_sha256=code,execution_args=['analyse'],
        dataset=old['dataset']|dict(id=METHOD,case_count=len(qs),content_sha256=sha,questions_file_sha256=sha,
            split_manifest_sha256=digest(split),exposure=RULE['scope']),analysis=dict(method_version=METHOD,selection=sel,
            code_sha256=code,scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    pf=client.preflight(plan);save(OUT/'preflight.json',pf)
    source=parents[SIB.name]['id']
    assert any(m['run_id']==source and 'same_acquisition_key' in m['reasons'] for m in pf['matches'])
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    reg=client.start(pf,'sibling-margin-'+digest(plan)[:18],'analysis_only',WHY,source)
    save(OUT/'registration.json',reg);shutil.copyfile(ENTRY,OUT/'test.py')
    print('Frozen',reg['id'],len(qs),'prompts,',len(order),'families',flush=True)


def centre(v):
    return v-v.mean(axis=-1,keepdims=True)


def contrast(values):
    return centre(values[:,0]-values[:,1])


def gain(source,target):
    denom=float(np.sum(source*source))
    return max(0.,float(np.sum(source*target))/denom) if denom else 0.


def analyse():
    checked_dir(OUT,96*2**20,operation='跨问法原始分差复算')
    p=read(OUT/'protocol.json'); meta=read(OUT/'material.json'); h=read(OUT/'history.json')
    assert read(OUT/'registration.json')['state']=='running'
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and digest(RULE)==p['analysis']['scoring_sha256']
    for key in ('material','history'):
        assert file_sha(OUT/(key+'.json'))==p['analysis']['selection'][key]
    assert file_sha(OUT/'questions.jsonl')==p['dataset']['questions_file_sha256']
    for d,_ in SOURCES:
        assert all(file_sha(d/k)==sha for k,sha in h['parents'][d.name]['files'].items())
    qs={q['case_id']:q for q in rows(OUT/'questions.jsonl')}
    parent={r['case_id']:r for r in rows(CAP/'case_results.jsonl') if r['panel']=='photo'}
    # Select by archived discovery case ID before loading any original outcomes.
    selected={}
    import re
    ids=re.compile(rb'"case_id"\s*:\s*"([^"]+)"')
    for line in (SOURCE/'case_results.jsonl').open('rb'):
        match=ids.search(line)
        if match and match.group(1).decode() in qs:
            r=json.loads(line);selected[r['case_id']]=r
    assert set(selected)==set(parent)==set(qs)
    with np.load(SIB/'discovery-native.npz',allow_pickle=False) as f:
        native={str(k):row.astype('float64') for k,row in zip(f['case_ids'],f['gua39']) if str(k) in qs}
    assert set(native)==set(qs)
    for k,r in selected.items():
        assert r['input']==parent[k]['input']==qs[k]['prompt'] and r['top']==parent[k]['top']
        assert len(r['scores'])==len(COLORS) and native[k].shape==(4,3)
    groups={g['family']:g['cases'] for g in rows(CAP/'pairs.jsonl') if g['panel']=='photo'}
    fams=meta['split']['calibration']+meta['split']['evaluation'];nfit=len(meta['split']['calibration'])
    slots=[groups[f] for f in fams]
    for ids4 in slots:
        a,b,c,d=(parent[i] for i in ids4)
        assert [a['frame'],b['frame'],c['frame'],d['frame']]==[0,0,1,1]
        assert a['member']==c['member']<b['member']==d['member']
    grouped=np.array([[selected[k]['scores'] for k in g] for g in slots])
    ax=[contrast(grouped[:,2*f:2*f+2,:]) for f in range(2)]
    A=np.array([[native[k][:,2] for k in g] for g in slots])
    ax_native=[A[:,2*f]-A[:,2*f+1] for f in range(2)]
    mass=np.array([[parent[k]['train_mass'] for k in g[:2]] for g in slots])
    physical_prior=contrast(np.log1p(mass))
    held=np.array([[parent[k]['held_mass'] for k in g[:2]] for g in slots])
    held=held/held.sum(axis=2,keepdims=True)
    physical_contrast=contrast(held)
    methods=['own','zero','photo','foil','mlp4']; records=[]; tests=[]; fits=[]
    for source_frame,(x,y) in enumerate((ax,ax[::-1])):
        target_frame=1-source_frame
        k=gain(x[:nfit],y[:nfit]); t=gain(physical_prior[:nfit],y[:nfit])
        X=ax_native[source_frame]; scale=np.sqrt(np.mean(X[:nfit]**2,axis=0)); scale[scale==0]=1
        X=X/scale
        ridge=np.linalg.solve(X[:nfit].T@X[:nfit]+nfit*np.eye(4),X[:nfit].T@y[:nfit])
        fits.append(dict(source=source_frame,gain=k,photo_gain=t,scale=scale.tolist(),ridge=ridge.tolist()))
        direction=[]
        for j,fam in enumerate(fams):
            # Evaluation foils can only come from the calibration fold. Even for descriptive fit rows exclude self.
            pool=[i for i in range(nfit) if i!=j and np.linalg.norm(x[i])>0]
            norm=np.linalg.norm(x[j])
            cos=np.array([np.dot(x[i],x[j])/(np.linalg.norm(x[i])*norm) if norm else 0 for i in pool])
            choice=int(np.argmax(abs(cos))); fi=pool[choice]
            own=k*x[j]; foil=x[fi]*(1 if cos[choice]>=0 else -1)*np.linalg.norm(own)/np.linalg.norm(x[fi])
            assert abs(np.linalg.norm(own)-np.linalg.norm(foil))<1e-9
            pred=dict(own=own,zero=np.zeros_like(own),photo=t*physical_prior[j],foil=foil,mlp4=X[j]@ridge)
            err={m:float(np.mean((v-y[j])**2)**.5) for m,v in pred.items()}
            ca,cb=np.argmax(mass[j],axis=1);distinct=bool(ca!=cb)
            score=lambda v:float(v[ca]-v[cb]) if distinct else None
            rec=dict(family=fam,split='calibration' if j<nfit else 'evaluation',source_frame=source_frame,target_frame=target_frame,
                cases=slots[j],contrast=y[j].tolist(),source=x[j].tolist(),native_activations=ax_native[source_frame][j].tolist(),
                predictions={m:v.tolist() for m,v in pred.items()},rmse=err,foil_family=fams[fi],foil_cos=float(cos[choice]),
                modal=[COLORS[ca],COLORS[cb]],source_physical_margin=score(x[j]),target_physical_margin=score(y[j]),
                held_photo_margin=score(physical_contrast[j]))
            records.append(rec)
            if j>=nfit:direction.append(rec)
        for candidate in ('own','mlp4'):
            for baseline in (['zero','photo','foil'] if candidate=='own' else ['zero','photo','foil','own']):
                diffs=np.array([r['rmse'][baseline]-r['rmse'][candidate] for r in direction])
                wins=int(sum(diffs>0));prob=tail(len(diffs),wins);delta=float(diffs.mean())
                tests.append(dict(source=source_frame,candidate=candidate,baseline=baseline,n=len(diffs),wins=wins,
                    p=prob,mean_gain=delta,pass_gate=bool(delta>=.10 and prob<=.05)))
    save(OUT/'fits.json',fits);write_lines(OUT/'pairs.jsonl',records)
    write_lines(OUT/'case_results.jsonl',[dict(case_id=i,family=r['family'],name=r['name'],sense=r['member'],frame=r['frame'],
        split='calibration' if r['family'] in fams[:nfit] else 'evaluation',input=r['input'],input_ids=r['input_ids'],
        first_token=r['raw_token'],first_id=r['top'],scores=selected[i]['scores'],gua=native[i].tolist(),
        train_mass=r['train_mass'],held_mass=r['held_mass'],possible=r['possible'],completion=r['completion'],
        missing=r['missing'],source_run=h['parents'][SOURCE.name]['id']) for i,r in parent.items()])
    evaluation=[r for r in records if r['split']=='evaluation' and r['source_frame']==0]
    diff=[r for r in evaluation if r['held_photo_margin'] is not None]
    stats=dict(families=len(diff),both_positive=sum(r['target_physical_margin']>0 and r['source_physical_margin']>0 for r in diff),
        both_negative=sum(r['target_physical_margin']<0 and r['source_physical_margin']<0 for r in diff),
        mixed_or_tied=sum(r['target_physical_margin']*r['source_physical_margin']<=0 for r in diff),
        photo_positive=sum(r['held_photo_margin']>0 for r in diff),
        both_positive_photo_positive=sum(min(r['target_physical_margin'],r['source_physical_margin'],r['held_photo_margin'])>0 for r in diff))
    info=dict(run=read(OUT/'registration.json')['id'],state='completed',colours=COLORS,calibration=nfit,evaluation=len(evaluation),
        tests=tests,physical=stats,new_forwards=0,confirmed_on_new_data=False,
        passed={c:all(v['pass_gate'] for v in tests if v['candidate']==c) for c in ['own','mlp4']})
    save(OUT/'conclusion.json',info)
    (OUT/'output.log').write_text(json.dumps(info,ensure_ascii=False)+'\n',encoding='utf8')
    print('Measured',len(qs),'prompts;',info['passed'],stats,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    elif sys.argv[1]=='analyse':analyse()
    else:raise ValueError('register or analyse')
