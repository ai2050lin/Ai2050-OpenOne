"""Trace incoming residual and forty attention writes into the native B38/U5187 value row."""
from pathlib import Path
import json
import shutil
import sys
from urllib.parse import urlencode

import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
import free_b38_gate_value_sources as prior
from green_source_shape_technical import (CENTER, MDL, TOKEN_FILE, Center, Client, assert_closed,
    checked_dir, digest, file_sha, read, readback, save, snapshot, validate_plan, write_questions)
from white_source_shape_field_preflight import lines

native = prior.parent
OUT = prior.OUT.parent / 'free_b38_value_route_v1'
RUN = 'free-b38-value-route-v1'
METHOD = 'free-b38-value-route.v1'
SCRIPT = Path(__file__)
VIEW = SCRIPT.with_name('free_b38_value_route.html')
RULE = dict(
    subject='Open alias-paired option-free flower and fruit recall, actual final prompt token. U5187 up_proj only. 16 discovery genera, 44 nonoverlapping previously opened evaluation genera, four organ/frame cells, primary layout only. Nandina and padding repeats separately. Read actual first words; no new answers, GPU allocation, blind cohort or intervention.',
    identity='Using actual post-attention RMSNorm gamma and U5187 up row, express actual preactivation as the incoming residual read with its own RMS plus 40 native pre-O weighted-value head writes through the O matrix scaled by incoming RMS. Separately record attention addition/projection rounding, change to post-attention RMS, native normalization rounding and native up matmul rounding. Compare predicted arm and alias delta to native up without rounding corrections but including RMS change: per-split relative RMSE <=1% arm and <=3% alias; closure <=1e-6 with corrections; stop inference if it fails.',
    predictors='No post-attention state, output token, post RMS, or native up as a prediction input. Four fixed models: constant, incoming-residual read, incoming plus four selected heads, incoming plus all 40. Each receives its own discovery median remaining target per organ/frame. Select four native heads by RMS of signed alias write difference at PRE RMS on discovery main layout only; ties by native head ID. Also report old red/white direct group on same target descriptively. Never count repeats as additional genera.',
    control='Use archived choose_controls with one four-head candidate set, seed as in parent, .20 empirical-quantile maximum on four discovery metrics: pre-O vector RMS, fraction above pooled activation median, actual O projected residual write RMS norm, and norm of O block mapped into the U5187 value direction. Up to 64 distinct sets; minimum 8. Per-genus matched loss is median across sets, each with its own discovery bias.',
    gate='Per each of four panels, compare incoming vs constant, incoming+all vs incoming, incoming+four vs incoming, incoming+four vs matched and incoming+all vs constant. Each requires >=10% reduction in MAE and paired one-sided exact sign p*20<=.05. Report all five separately, including negative results. For four-head specificity require both incremental and matched comparisons across all four panels. Full-coordinate identity algebra and held prediction are separate; no fractions of memory.',
    provenance='Freeze priors, IDs, controls and technical criteria before held scoring. Counts at answer strictly differ from faithful typical colour. Retain all opposite, unchanged, and non-red/white free words. No source token attribution, shape/copy specificity, independent replication or causal test in these fields.')


def client():
    return Client(CENTER, token_file=TOKEN_FILE)


def search():
    api = client()
    assert_closed(Center(CENTER, TOKEN_FILE))
    response = {}
    for k, v in [('method', METHOD), ('q', 'U5187'), ('q', 'B38'), ('q', '无档案'), ('q', '值投影')]:
        result = api.request('/runs?' + urlencode({k:v, 'limit':50}))
        rows = result.get('runs',result.get('items',[]))
        assert rows or result['total']==0
        response[v] = dict(total=result['total'], ids=[x['id'] for x in rows])
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json', response)
    print({k:x['total'] for k,x in response.items()}, flush=True)


def register():
    api = client()
    assert_closed(Center(CENTER,TOKEN_FILE))
    checked_parent = native.branch.old.base.parent(api,prior.OUT,['protocol.json','conclusion.json','case_results.jsonl','questions.jsonl'])
    location = read(native.branch.OUT/'run-location.json')
    source = Path(read(Path(location['record'])/'review.json')['scratch'])
    rec = api.request('/runs/'+location['run_id']+'/receipt?verify=true')
    assert rec['readback_verified'] and rec['receipt_sha256']==read(native.branch.OUT/'readback.json')['receipt_sha256']
    files = {a['name']:a['sha256'] for a in rec['artifacts']}
    use = ['protocol.json','cohort-native.npz','pilot-native.npz','questions.jsonl']
    assert all(file_sha(source/n)==files[n] for n in use)
    plan = read(source/'protocol.json')
    assert snapshot(MDL)==plan['acquisition']['model_snapshot'] and file_sha(MDL/'tokenizer.json')==plan['acquisition']['tokenizer_sha256']
    code = {p.name:file_sha(p) for p in (SCRIPT,VIEW,Path(native.__file__),Path(native.branch.old.base.organ.__file__))}
    spec = dict(rule=RULE,parent=checked_parent,field_receipt=rec['receipt_sha256'],native={n:files[n] for n in use},code=code)
    plan.update(title='同株换名时 B38/U5187 的值来自传入残差还是本层各头',
                objective=RULE['subject'],principle=RULE['identity'],criteria=RULE['gate'],
                hypothesis='Four native B38 attention writes add predictive information to the incoming residual read for U5187 up.',
                alternatives='Incoming residual alone, distributed head writes or shared normalization account for the alias effect.',
                analysis=dict(method_version=METHOD,selection=spec,code_sha256=digest(code),scoring_sha256=digest(RULE),
                              required_artifact_roles=['questions','case_results','results','script','protocol','log','reproducibility']))
    validate_plan(plan)
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0 and not api.request('/runs?method='+METHOD+'&limit=1')['total']
        pf=api.preflight(plan)
        assert any(x['run_id']==location['run_id'] and 'same_acquisition_key' in x['reasons'] for x in pf['matches'])
        save(OUT/'preflight.json',pf)
        save(OUT/'protocol.json',plan)
        save(OUT/'registration.json',api.start(pf,RUN,'analysis_only','拆分进入 U5187 的残差信号与每个原生头的新增写入，留出属检验增量和替代组。',prior.RUN))
    assert digest(read(OUT/'protocol.json'))==digest(plan)
    return source


def arms(path, pairs, weight, gamma, wo, coeff, eps):
    unpack=native.branch.old.base.organ.unpack
    bf16=native.branch.old.base.round_bf16
    needed={c for r in pairs for c in r['ids']}
    with np.load(path,allow_pickle=False) as z:
        ids=z['ids'].tolist()
        take=[i for i,v in enumerate(ids) if v in needed]
        keys={(ids[i],int(s)):k for k,(i,s) in enumerate(zip(take,z['shift'][take]))}
        f=unpack(z['fields'][take,1:3,1])
        x,post=f[:,0],f[:,1]
        h=unpack(z['heads'][take]).reshape(-1,40,128)
        truth=unpack(z['u'][take,5187])
    ix=np.array([[keys[c,r['shift']] for c in r['ids']] for r in pairs])
    np.testing.assert_array_equal(truth[ix], [r['measurements']['5187']['preactivation'] for r in pairs])
    den=lambda t:np.sqrt(np.mean(t*t,axis=1)+eps)
    pre_r,post_r=den(x),den(post)
    direct=weight*gamma
    before=x@direct/pre_r
    heads=np.sum(h*coeff,axis=2)/pre_r[:,None]
    extra=(post@direct-x@direct)/pre_r-heads.sum(1)
    scale=(post@direct)*(1/post_r-1/pre_r)
    post32=post.astype(np.float32)
    norm=bf16(bf16(post32*(np.mean(post32**2,axis=1,keepdims=True)+eps)**(-.5))*gamma)
    reconstructed=norm@weight
    norm_round=reconstructed-post@direct/post_r
    mul_round=truth-reconstructed
    cols=np.column_stack([before,heads,scale,extra,norm_round,mul_round])
    predicted=before+heads.sum(1)+scale
    diff=lambda a:a[ix[:,1]]-a[ix[:,0]]
    err=predicted-truth
    checks=dict(relative_arm=float(np.linalg.norm(err)/np.linalg.norm(truth)),
                relative_difference=float(np.linalg.norm(diff(err))/np.linalg.norm(diff(truth))),
                closure=float(np.max(abs(cols.sum(1)-truth))))
    controls=None
    if pairs[0]['split']=='discovery':
        use=ix[[r['shift']==0 for r in pairs]]
        assert len(use)==64
        v=h[use.ravel()]
        amp=np.sqrt(np.mean(v*v,axis=-1))
        dose=[]
        for j in range(40):
            written=v[:,j]@wo[:,128*j:128*(j+1)].T
            dose.append(np.sqrt(np.mean(np.sum(written**2,axis=1))))
        selected=np.argsort(-np.mean((heads[use[:,1]]-heads[use[:,0]])**2,axis=0),kind='stable')[:4].tolist()
        metrics=[np.sqrt(np.mean(amp**2,axis=0)),(amp>=np.median(amp)).mean(0),np.array(dose),np.linalg.norm(coeff,axis=1)]
        controls=native.choose_controls(metrics,dict(shared=selected,difference=selected),'head')['difference']
        controls['selected']=selected
    return ix,cols,truth,checks,controls


def compare(errors, reference):
    delta=reference-errors
    n=int(np.count_nonzero(delta))
    wins=int(sum(delta>0))
    p=min(1.,20*float(binomtest(wins,n,.5,alternative='greater').pvalue)) if n else 1.
    reduction=float(1-errors.mean()/reference.mean()) if reference.mean()>0 else None
    return dict(reduction=reduction,adjusted_p=p,wins=wins,n=n,
                passed=reduction is not None and reduction>=.1 and p<=.05)


def predictors(rows,freeze):
    x=np.asarray([r['delta'] for r in rows])
    before=x[:,0]
    h=x[:,1:41]
    effects=dict(constant=np.zeros(len(x)),incoming=before,
                 four=before+h[:,freeze['selected']].sum(1),all_heads=before+h.sum(1),
                 old_output_group=before+h[:,[16,20,22,0]].sum(1))
    for i,ids in enumerate(freeze['groups']):
        effects['control'+str(i)]=before+h[:,ids].sum(1)
    return effects


def score(rows,freeze):
    out={}
    for part in ('flower','fruit'):
        for frame in (0,1):
            subset=lambda s:[r for r in rows if (r['part'],r['frame'],r['split'],r['shift'])==(part,frame,s,0)]
            fit,held=subset('discovery'),subset('new')
            assert len(set(r['genus'] for r in fit))==len(fit)==16
            assert len(set(r['genus'] for r in held))==len(held)==44
            assert not {r['genus'] for r in fit}&{r['genus'] for r in held}
            train=predictors(fit,freeze)
            biases={k:float(np.median([r['target_delta'] for r in fit]-v)) for k,v in train.items()}
            errors={}
            for k,pred in predictors(held,freeze).items():
                errors[k]=abs(pred+biases[k]-[r['target_delta'] for r in held])
            comparisons={a+'_vs_'+b:compare(errors[a],errors[b]) for a,b in [
                ('incoming','constant'),('all_heads','incoming'),('all_heads','constant'),('four','incoming')]}
            controls=[v for k,v in errors.items() if k.startswith('control')]
            comparisons['four_vs_matched']=compare(errors['four'],np.median(controls,axis=0)) if len(controls)>=8 else None
            out[f'{part}/{frame}']=dict(genera=len(held),biases=biases,comparisons=comparisons,
                                        mae={k:float(v.mean()) for k,v in errors.items() if not k.startswith('control')})
    return out


def compute(source):
    matrix=native.branch.old.base.organ.matrix
    weight=matrix('model.layers.38.mlp.up_proj.weight',[5187])[0]
    gamma=matrix('model.layers.38.post_attention_layernorm.weight')
    wo=matrix('model.layers.38.self_attn.o_proj.weight')
    coeff=((weight*gamma)@wo).reshape(40,128)
    eps=read(MDL/'config.json')['rms_norm_eps']
    pairs=lines(prior.OUT/'case_results.jsonl')
    rows=[];checks={}
    for split,name in [('discovery','cohort'),('new','cohort'),('index','pilot')]:
        batch=[r for r in pairs if r['split']==split]
        ix,cols,truth,checks[split],group=arms(source/(name+'-native.npz'),batch,weight,gamma,wo,coeff,eps)
        if group is not None:
            freeze=group
            if (OUT/'frozen-heads.json').exists():
                assert read(OUT/'frozen-heads.json')==json.loads(json.dumps(freeze))
            save(OUT/'frozen-heads.json',freeze)
        for r,(l,c) in zip(batch,ix,strict=True):
            row={k:r[k] for k in ('genus','names','part','frame','split','shift','ids','prompts','measured_first','archived_answers','source')}
            row.update(arms=cols[[l,c]].tolist(),delta=(cols[c]-cols[l]).tolist(),targets=truth[[l,c]].tolist(),target_delta=float(truth[c]-truth[l]))
            rows.append(row)
        print(split,len(batch),checks[split],flush=True)
    passed=all(v['relative_arm']<=.01 and v['relative_difference']<=.03 and v['closure']<=1e-6 for v in checks.values())
    report=dict(technical=checks,technical_passed=passed,panels=score(rows,freeze) if passed else None,
                pairs=len(rows),gpu_minutes=0,controls=len(freeze['groups']),selected=freeze['selected'],limitations=RULE['provenance'])
    save(OUT/'conclusion.json',report)
    write_questions(OUT/'case_results.jsonl',rows)
    shutil.copyfile(source/'questions.jsonl',OUT/'questions.jsonl')
    lib=prior.HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=VIEW.read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    data=json.dumps(dict(rows=rows,heads=freeze['selected']),ensure_ascii=False).replace('</','<\\/')
    (OUT/'value-route-3d.html').write_text(template.replace('__DATA__',data),encoding='utf8')
    (OUT/'runtime.log').write_text(json.dumps(dict(order=['discovery freeze','44 evaluation genera','index'],checks=checks,technical_passed=passed,gpu_minutes=0)),encoding='utf8')


def archive():
    assert read(OUT/'browser-check.json')['errors']==[]
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol',
           'frozen-heads.json':'reproducibility','value-route-3d.html':'derived','runtime.log':'log','registration.json':'reproducibility',
           'preflight.json':'reproducibility','centre-search.json':'reproducibility','browser-check.json':'reproducibility'}
    for p in (SCRIPT,VIEW):
        shutil.copyfile(p,OUT/p.name)
        files[p.name]='script' if p==SCRIPT else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in files.items()]))
    rec=client().submit(RUN,OUT/'archive-files.json','completed','按属分开复算 B38 传入残差、40 个头、归一化与舍入，记录带对照的留出检验及同题回放。')
    readback(Center(CENTER,TOKEN_FILE),OUT,RUN,rec)
    print('Verified',len(rec['artifacts']),flush=True)


if __name__=='__main__':
    checked_dir(OUT,128*2**20,operation='B38 单元值来源')
    action=sys.argv[1]
    if action=='search':
        search()
    elif action=='compute':
        source=register()
        with threadpool_limits(limits=4):
            compute(source)
    elif action=='archive':
        archive()
    else:
        raise ValueError(action)
