"""Trace B38 U5187 and U639 from native residual coordinates through their SwiGLU writes."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import free_b38_alias_writers as parent
from green_source_shape_technical import (CENTER,MDL,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,read,readback,save,snapshot,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

HERE=parent.HERE
OUT=parent.OUT.parent/'free_b38_gate_value_sources_v1'
RUN='free-b38-gate-value-sources-v1'
METHOD='free-b38-gate-value-sources.v1'
SCRIPT=HERE/'free_b38_gate_value_sources.py'
VIEW=HERE/'free_b38_coordinate_sources.html'
TARGETS=[(5187,'u',1),(639,'g',0)]
RULE=dict(
    scope='The observed Nandina contrast suggested value change in unit 5187 and SiLU gate change in 639. Fix exactly these two predictions. Test them on original 44 other, historically opened genera separately by organ and frame. Use 16 discovery genera for priors and coordinate selection only. This is a retrospective native computation test, no GPU, no intervention and no fresh independent blind.',
    native='Reconstruct each selected native preactivation at the actual last prompt token. x is measured B38 post-attention residual, normalized by actual post-attention RMSNorm with native BF16 cast before and after gamma multiplication. Multiply by every column of the correct up_proj or gate_proj row. Compare full sum vs actual native projection: require relative RMS <=.01 per split/branch and every arm absolute error <=.04*(1+abs(native)). Include common-minus-Latin difference, BF16 residuals and split-specific precision. Further branches are gated by this calibration.',
    branch='Compare stored signed gate-change and value-change contributions to the actual normalized direct red/white write difference of the same unit. Primary value for 5187, gate for 639. On all 44 held genera in each cell require primary term absolute magnitude exceeds opposite term in at least 75 percent of pairs. Its error for native write difference must fall >=25% versus opposite-only and versus median discovery write; exact paired sign test p*16 <=.05 against both, in every cell. Use terms alone with no held bias, scale or rounding addition. Descriptive native decomposition conditional on observing both input branches.',
    coordinates='Top 16 input coordinates of the selected parameter row by RMS of signed contribution to the alias preactivation difference in discovery, both organs and frames with equal genus weighting; native ID tiebreak. Freeze before evaluating 44 genera. Test sum of selected native input contributions plus cell-specific median discovery residual vs actual held preactivation difference. Compare median discovery target and median per-genus loss of matched 16-coordinate sets. Match coefficient sign and within .10 empirical quantile simultaneously on abs(weight), RMS normalized input and RMS same-genus alias input difference, nearest 32 per coordinate, excluding its chosen set. Seed 3735004, up to 64 distinct sets in 2048 attempts; >=8 needed for control gate. Require >=10% lower mean absolute error and paired one-sided sign p*16<=.05 against each comparator across all four held cells. Keep missing match reasons and unmodeled write.',
    counterexamples='Index and repeated layout report separately, keep reversed branch dominance, neutral or unchanged actual first words and full prompt IDs. Retain example-specific weights and signed coordinate values. Computation is in native basis on this snapshot; no inference that a coordinate is a stored colour fact.')


def register():
    cli=Client(CENTER,token_file=TOKEN_FILE);ctr=Center(CENTER,TOKEN_FILE);assert_closed(ctr)
    first=parent.branch.old.base.parent(cli,parent.OUT,['protocol.json','case_results.jsonl','questions.jsonl','frozen-groups.json','conclusion.json'])
    loc=read(parent.branch.OUT/'run-location.json')
    src=Path(read(Path(loc['record'])/'review.json')['scratch'])
    r=cli.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    assert r['receipt_sha256']==read(parent.branch.OUT/'readback.json')['receipt_sha256'] and r['readback_verified']
    objects={v['name']:v['sha256'] for v in r['artifacts']}
    names=['pilot-native.npz','cohort-native.npz','questions.jsonl','protocol.json']
    assert all(file_sha(src/n)==objects[n] for n in names)
    plan=read(src/'protocol.json');assert snapshot(MDL)==plan['acquisition']['model_snapshot']
    spec=dict(rule=RULE,targets=TARGETS,branch_parent=first,field_receipt=r['receipt_sha256'],native={n:objects[n] for n in names},
              code={p.name:file_sha(p) for p in [SCRIPT,VIEW,Path(parent.__file__),Path(parent.branch.old.base.__file__)]})
    plan.update(title='B38/U5187 的值、U639 的门能否跨属复现，哪些残差坐标驱动它们',objective=RULE['scope'],
        hypothesis='Value versus gate dominance and a small native input coordinate set persist under genus and wording change.',
        alternatives='Index-specific gating, several residual coordinates, shared input scale or limited matched controls.',
        criteria=RULE['native']+' '+RULE['branch']+' '+RULE['coordinates'],principle=RULE['native'],
        analysis=dict(method_version=METHOD,selection=spec,code_sha256=digest(spec['code']),scoring_sha256=digest(RULE),
                      required_artifact_roles=['questions','case_results','results','script','protocol','reproducibility','log']))
    validate_plan(plan)
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0 and not cli.request('/runs?method='+METHOD+'&limit=1')['total']
        pf=cli.preflight(plan);assert any(v['run_id']==parent.RUN and 'same_acquisition_key' in v['reasons'] for v in pf['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pf)
        save(OUT/'registration.json',cli.start(pf,RUN,'analysis_only','针对南天竹两个候选的相反分支规律，复核全部5120项参数来源及等容量预测。',parent.RUN))
    assert digest(read(OUT/'protocol.json'))==digest(plan)
    return src


def coordinate_group(x,dx,w,seed):
    amp=np.sqrt(np.mean(dx*dx,axis=0))
    selected=np.argsort(-abs(w)*amp,kind='stable')[:16].tolist()
    ranks=np.stack([rankdata(v)/len(w) for v in [abs(w),np.sqrt(np.mean(x*x,axis=0)),amp]],axis=1)
    pools=[];counts=[];rng=np.random.default_rng(seed);groups=set()
    for j in selected:
        ds=np.max(abs(ranks-ranks[j]),axis=1)
        eligible=sorted((int(k) for k in np.flatnonzero((ds<=.10)&(np.sign(w)==np.sign(w[j]))) if k not in selected),key=lambda k:(ds[k],k))
        counts.append(len(eligible));pools.append(eligible[:32])
    if all(pools):
        for _ in range(2048):
            group=set()
            for j in sorted(range(16),key=lambda k:(len(pools[k]),k)):
                options=[k for k in pools[j] if k not in group]
                if not options:break
                group.add(options[int(rng.integers(len(options)))])
            if len(group)==16:groups.add(tuple(sorted(group)))
            if len(groups)>=64:break
    return dict(selected=selected,counts=counts,pools=pools,groups=sorted(groups),weights=w[selected].tolist())


def errtest(base,est,minimum):
    from scipy.stats import binomtest
    d=base-est;n=int(np.sum(d!=0));wins=int(np.sum(d>0))
    p=float(min(1.,16*binomtest(wins,n,.5,alternative='greater').pvalue)) if n else 1.
    reduction=float(1-est.mean()/base.mean()) if base.mean()>0 else None
    return dict(non_ties=n,wins=wins,adjusted_p=p,reduction=reduction,passed=bool(reduction is not None and reduction>=minimum and p<=.05))


def compute(src):
    matrix=parent.branch.old.base.organ.matrix
    unpack=parent.branch.old.base.organ.unpack
    bf16=parent.branch.old.base.round_bf16
    gamma=matrix('model.layers.38.post_attention_layernorm.weight')
    eps=read(MDL/'config.json')['rms_norm_eps']
    weights=np.stack([matrix('model.layers.38.mlp.'+('up_proj' if b=='u' else 'gate_proj')+'.weight',[u])[0] for u,b,_ in TARGETS])
    parents=lines(parent.OUT/'case_results.jsonl');records=[];frozen={};technical={}
    for split,stage in [('discovery','cohort'),('new','cohort'),('index','pilot')]:
        pairs=[r for r in parents if r['split']==split];needed={c for r in pairs for c in r['ids']}
        with np.load(src/(stage+'-native.npz'),allow_pickle=False) as z:
            ids=z['ids'].tolist();take=[i for i,c in enumerate(ids) if c in needed];shifts=z['shift'][take]
            ix={(ids[k],int(shifts[j])):j for j,k in enumerate(take)}
            raw=unpack(z['fields'][take,2,1])
            actual=np.stack([unpack(z[b][take,u]) for u,b,_ in TARGETS],axis=1)
        x=raw.astype(np.float32)
        x=bf16(bf16(x*(np.mean(x*x,axis=1,keepdims=True)+eps)**(-.5))*gamma)
        full=x@weights.T;err=full-actual
        technical[split]={str(u):dict(rms_relative=float(np.linalg.norm(err[:,j])/np.linalg.norm(actual[:,j])),
            max_relative_to_one_plus=float(np.max(abs(err[:,j])/(1+abs(actual[:,j]))))) for j,(u,_,_) in enumerate(TARGETS)}
        lookup=np.asarray([[ix[(c,r['shift'])] for c in r['ids']] for r in pairs]);dx=x[lookup[:,1]]-x[lookup[:,0]]
        if split=='discovery':
            base=np.array([r['shift']==0 for r in pairs]);assert sum(base)==64
            for j,(u,b,_) in enumerate(TARGETS):frozen[str(u)]=coordinate_group(x[lookup[base].ravel()],dx[base],weights[j],3735004+j)
            save(OUT/'coordinate-freeze.json',frozen)
        for i,r in enumerate(pairs):
            l,c=lookup[i];rec={k:r[k] for k in ('genus','names','part','frame','split','shift','ids','prompts','archived_answers','measured_first','source')}
            measurements={}
            for j,(u,b,branch_index) in enumerate(TARGETS):
                f=frozen[str(u)];selected=f['selected'];p=r['parts']['mlp'];col=p['ids'].index(u)
                ts=np.asarray(p['gate_up_scale_round'])[:,col]
                terms=dx[i]*weights[j];controls=np.asarray(f['groups'])
                measurements[str(u)]=dict(projection=b,branch_terms=ts.tolist(),write=float(p['difference'][col]),
                    branches=[float(ts[branch_index]),float(ts[1-branch_index])],preactivation=actual[[l,c],j].tolist(),
                    total=float(actual[c,j]-actual[l,j]),full=float(terms.sum()),chosen=float(terms[selected].sum()),
                    contributions=terms[selected].tolist(),normalized_native_inputs=x[[l,c]][:,selected].tolist(),
                    controls=terms[controls].sum(1).tolist() if len(controls) else [])
                assert abs(float(ts.sum())-p['difference'][col])<1e-10
            records.append(rec|dict(measurements=measurements))
    ok=all(v['rms_relative']<=.01 and v['max_relative_to_one_plus']<=.04 for c in technical.values() for v in c.values())
    panels={}
    if ok:
        for part in ('flower','fruit'):
            for frame in (0,1):
                panel={}
                for u,_,_ in TARGETS:
                    choose=lambda s:[r['measurements'][str(u)] for r in records if (r['split'],r['part'],r['frame'],r['shift'])==(s,part,frame,0)]
                    fit=choose('discovery');held=choose('new');assert (len(fit),len(held))==(16,44)
                    vals=lambda rs,k:np.asarray([v[k] for v in rs])
                    wt=vals(held,'write');main,other=vals(held,'branches').T
                    base=abs(wt-np.median(vals(fit,'write')));ea=abs(main-wt);eo=abs(other-wt)
                    b=dict(dominant=int(sum(abs(main)>abs(other))),total=len(wt),median_error=float(np.median(ea)),
                           opposite=errtest(eo,ea,.25),prior=errtest(base,ea,.25))
                    b['passed']=b['dominant']>=.75*len(wt) and b['opposite']['passed'] and b['prior']['passed']
                    truth=vals(held,'total');tr=vals(fit,'total');error=abs(truth-vals(held,'chosen')-np.median(tr-vals(fit,'chosen')))
                    prior=abs(truth-np.median(tr));ctrl=vals(held,'controls')
                    coord=dict(controls=ctrl.shape[1],mae=float(error.mean()),prior_mae=float(prior.mean()),constant=errtest(prior,error,.10),matched=None)
                    if ctrl.shape[1]>=8:
                        ce=np.median(abs(truth[:,None]-ctrl-np.median(tr[:,None]-vals(fit,'controls'),axis=0)),axis=1)
                        coord.update(matched_mae=float(ce.mean()),matched=errtest(ce,error,.10))
                    coord['passed']=bool(coord['constant']['passed'] and coord['matched'] and coord['matched']['passed'])
                    panel[str(u)]=dict(branch=b,coordinates=coord)
                panels[f'{part}/{frame}']=panel
    save(OUT/'conclusion.json',dict(technical=technical,technical_passed=ok,panels=panels,gpu_seconds=0,limit='Conditional arithmetic and same-snapshot input coordinates; index case used to propose branch identities; no new independent node or causal intervention.'))
    write_questions(OUT/'case_results.jsonl',records);shutil.copyfile(src/'questions.jsonl',OUT/'questions.jsonl')
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=VIEW.read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    data=[r|dict(measurements={k:{x:y for x,y in v.items() if x!='controls'} for k,v in r['measurements'].items()}) for r in records]
    (OUT/'coordinate-3d.html').write_text(template.replace('__DATA__',json.dumps(dict(rows=data,coords={k:{z:f[z] for z in ['weights','selected']} for k,f in frozen.items()}),ensure_ascii=False).replace('</','<\\/')),encoding='utf8')
    (OUT/'runtime.log').write_text(f'Checked actual B38 inputs for {len(records)} paired records. Native calibration {ok}. No GPU.\n',encoding='utf8')


def main(action):
    checked_dir(OUT,128*2**20,operation='B38原生单元参数读入复核');src=register()
    if action=='compute':
        with threadpool_limits(limits=4):compute(src)
        return
    assert action=='archive' and not read(OUT/'browser-check.json')['errors']
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','coordinate-freeze.json':'reproducibility',
           'coordinate-3d.html':'derived','runtime.log':'log','protocol.json':'protocol','registration.json':'reproducibility','preflight.json':'reproducibility',
           'centre-search.json':'reproducibility','browser-check.json':'reproducibility'}
    for p in (SCRIPT,VIEW):
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p==SCRIPT else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in files.items()]))
    cli=Client(CENTER,token_file=TOKEN_FILE)
    rec=cli.submit(RUN,OUT/'archive-files.json','completed','原生门和值的参数全坐标复算、冻结小组的跨属预测及置信边界。')
    readback(Center(CENTER,TOKEN_FILE),OUT,RUN,rec);print('Verified',len(rec['artifacts']))


if __name__=='__main__':main(sys.argv[1])
