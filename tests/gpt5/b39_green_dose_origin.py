"""Audit observed B39 dose errors at BF16 landing coordinates without a new forward."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request

import numpy as np
import torch

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/glm5'),str(ROOT)]
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from long_color_binding import MODEL,SNAPSHOT,checked_model_snapshot,progress
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan

ENTRY=ROOT/'tests/gpt5/b39_green_dose_origin.py'
OUT=ENTRY.parent/'result/b39_green_dose_audit_v1'
SOURCE=OUT.parent/'routine-work/run-xo7oqc02'
PARENT='routine-run-xo7oqc02-1795697167280519400'
PROOF='b04c661b78d61903a985c0edbf930a659915f60c0ae3a5429e18305cbe57576e'
METHOD='b39-green-dose-origin.v1'
ARMS=('G','U','GU')
FRAMES=('station','form')
SEED=313301
RULES=dict(parent=PARENT,receipt=PROOF,unit=16269,block=39,arms=ARMS,
    exposure='All 32 source families, 256 prompts, prior dose eligibility and 13/32 focus failures previously opened. No new prompt; all claims conditional and retrospective.',
    identity='Verify material, original 64 clean + 64 edited shards, question/token/donor/arm identity, behavior gates and all original full restores. With original Qwen3-14B down_proj, SiLU and BF16 at padded four by 736 shape, reconstruct clean and each of G/U/GU d exactly. Exact signed cyclic shift 137 then add to r and round BF16, subtract r. Require bitwise numeric equality to all archived d and controls. CUDA FP32 norms must reproduce native doses within max(1e-6,1e-6*dose), and every eligibility flag exactly; compare all 256 x 3 regardless of dose. Single terminal-layer matrix only. Any mismatch blocks all scientific claims.',
    decomposition='p=signed roll of d, c=actual after BF16 add. In FP64 sum(c^2-p^2) over coordinates, including zeroed, attenuated, amplified and unchanged. Partition net error by whether abs(p) is below, equal to, or above half the BF16 step adjacent to r in the direction of p. Distinguish p=0. Require exact ideal norm conservation to 1e-12 relative and squared energy closure to 1e-10*max(1,norm(d)^2). Both positive and negative edits and both signs of norm error counted; under- and over-band and apparent perfect cancellation retained.',
    prediction='Fixed half-step hypothesis: for >=10 of the 13 previously known form yellow-host/green-rival U failures the signed NET squared-dose error at coordinates with abs(p)==half the directional step explains >=50% of the observed signed discrepancy. Allow adverse contributions, opposing failure directions, under-half zeroing and above-half amplification. Do not interpret ratio in near-zero total errors. Counterexamples and most influential raw coordinate saved.',
    small_write='Within each family/frame compare native U-only yellow/green to blue/green, holding competitor green. Frozen claim in each frame: >=24/32 (and >=12/16 in each deterministic balanced half) have simultaneously yellow-host |effective BF16 gate| <=0.1*blue, actual d norm <=0.1*blue, |delta donor U| between 0.25x and 4x blue. Report native mixed-minus-host A, continuous input factors, linear norm of the one-column write, ratio and exceptions. This joint criterion distinguishes small gate alone from co-varying value contrast; do not claim unique mediation.',
    forecast='Before computing c, freeze features from r and measured d only. Eligible for prediction when dose>=.01. Dose predictors log dose and squared log dose. Local model adds fractions of ideal squared energy landing below half a directional ULP, exactly half, between half and one (strict), and squared-weight concentration. Misaligned control uses residual rolled by 91 only in feature calculation. No rounded control, labels, parity, exact rounding simulation, post-control values or other arms as input. Compare constant, dose, local and misaligned, fit using only opposite wording AND disjoint family half. Half by hash inside 8 length/early/queried-object strata, two of four families per half. Four folds each case scored once. Pool arms/roles ONLY in training. Fit train-standardized ridge linear regression for log(cnorm/dnorm) (positive ratio), and binary logistic ridge for original two-sided out-of-band probability, penalty 1 on standardized slopes, unpenalized intercept. No refitting thresholds. Zero-control ratios retained for classification, flagged for log-score omission. Require >=5 distinct families with failures and >=5 with passes in train (else fit unavailable) and in each assessed panel. Predictions are retrospective cross-fits on existing natural edits, not blind replication.',
    gates='Score each held-out wording across all arms and separately the 32 form yellow/green U cases. Aggregate family-equal mean Brier and mean absolute log-ratio error. Local must improve each metric >=10% over BOTH dose and misaligned, each paired family bootstrap mean improvement 95% CI lower>0 (40000 resamples, seed 313301; Bonferroni 12 for 3 panels x 2 metrics x 2 comparators). Every frozen eligible row needs held-out prediction for the metric; log ratio undefined at zero => no full-panel log-ratio claim. Log-ratio and Brier separate. Report fixed .5 risk threshold errors and directions for ratios. Trained forecasts distinct from deterministic reconstruction. Scientific prior gates and original dose decisions unchanged.')

def read(p):return json.loads(p.read_bytes())

def lines(p):return [json.loads(l) for l in p.read_bytes().splitlines()]

def freeze():
    checked_dir(OUT,128*2**20,operation='冻结原生剂量审查')
    source=read(OUT/'source-receipt.json')
    if source['receipt_sha256']!=PROOF or not source['readback_verified'] or not all((OUT/f'latest-{k}.json').exists() for k in ('exact','dose','unit')):
        raise ValueError('Official dedup and source proof required')
    prev=read(SOURCE/'protocol.json')
    plan=prev|dict(title='固定绿色时 B39/U16269 等幅控制的 BF16 残差落点、能量收支与失败预测',
        objective='解释蓝缺席的 13 个剂量失配，检验仅从编辑前落点间隔能否在另一问法和另一批家族预报失配。',
        principle='复用原题、B39 原始张量、编辑与对照；先冻规则，用原生矩阵复演后闭合能量收支，与只看剂量及错位背景比较。',
        hypothesis='半步舍入主导黄目标填表格的大部分失败，加入落点能量分布可改善失配预测。',
        alternatives='小源门值、供体值差也变小、非半步的放大或削弱、少数坐标主导，或剂量本身已足以预测。',
        criteria=RULES['prediction']+' '+RULES['gates'],
        analysis=dict(method_version=METHOD,selection=RULES,scoring_sha256=digest(RULES),code_sha256=file_sha(ENTRY),
            required_artifact_roles=['native_field','case_results','questions','results']),
        entrypoint_sha256=file_sha(ENTRY),execution_args=['analyze'])
    validate_plan(plan)
    path=OUT/'plan.json'
    if path.exists() and digest(read(path))!=digest(plan):raise ValueError('Plan already frozen')
    save(path,plan);print(digest(plan))

def rotated(d):
    return np.roll(d,137)*np.where(np.arange(len(d))%2,-1,1)

def spacing(r,p):
    bits=np.ascontiguousarray(r,dtype='<f4').view('<u4')
    if np.any(bits & 65535) or not np.isfinite(r).all():raise ValueError('Non-native residual')
    hi=(bits>>16).astype(np.int64)
    hi+=np.where(np.signbit(r)==np.signbit(p),1,-1)
    hi=np.where(r==0,np.where(np.signbit(p),0x8001,1),hi)
    adjacent=(hi.astype('<u4')<<16).view('<f4')
    return np.abs(adjacent.astype(float)-r)

def features(r,p):
    gap=spacing(r,p); z=np.abs(p)/gap
    w=p*p; total=w.sum()
    if not total:return [0.]*4
    w=w/total
    return [float(w[mask].sum()) for mask in (z<.5,z==.5,(z>.5)&(z<1))]+[float(w@w)]

def energy(r,d,c):
    p=rotated(d);gap=spacing(r,p);z=np.abs(p)/gap
    old=p*p;new=c*c;diff=new-old
    base=float(d@d);net=float(diff.sum())
    masks={'zeroed':(c==0)&(p!=0),'attenuated':(new<old)&(c!=0),'amplified':new>old,'unchanged':new==old}
    bands={'absent':p==0,'below':(p!=0)&(z<.5),'half':z==.5,'above':z>.5}
    def bins(labels):
        return {k:dict(n=int(m.sum()),input=float(old[m].sum()),output=float(new[m].sum()),net=float(diff[m].sum()))
                for k,m in labels.items()}
    groups=bins(masks);grid=bins(bands)
    if abs(old.sum()-base)>1e-12*max(base,1) or any(abs(sum(x['net'] for x in s.values())-(c@c-base))>1e-10*max(1,base) for s in (groups,grid)):
        raise ValueError('Energy closure failed')
    j=int(np.argmax(np.abs(diff)))
    return dict(groups=groups,bands=grid,net=net,base=base,plus=bins({'positive':p>0,'negative':p<0}),
        worst=dict(index=j,residual=float(r[j]),ideal=float(p[j]),actual=float(c[j]),step=float(gap[j]),
                   energy_error=float(diff[j]),source_index=(j-137)%len(r)))

def make_halves(qs):
    strata={}
    for q in qs.values():strata.setdefault((q['length'],q['early'],q['target']),set()).add(q['family_id'])
    if len(strata)!=8 or any(len(a)!=4 for a in strata.values()):raise ValueError('Family strata changed')
    return {f:j//2 for group in strata.values() for j,f in enumerate(sorted(group,key=lambda v:digest([SEED,v])))}

def read_matrix():
    from safetensors import safe_open
    checked_model_snapshot()
    key='model.layers.39.mlp.down_proj.weight'
    index=read(MODEL/'model.safetensors.index.json')['weight_map']
    with safe_open(MODEL/index[key],framework='pt',device='cpu',backend='pread') as f:
        w=f.get_tensor(key)
        if w.dtype!=torch.bfloat16 or tuple(w.shape)!=(5120,17408):raise ValueError('Wrong down projection')
        return w.cuda()

def run_panel(k,checked,qs,source_rows,w,folds,run):
    name=f'clean-{k:03d}.npz'; edits=f'write-{k:03d}.npz'
    with np.load(checked(name),allow_pickle=False) as cfile,np.load(checked(edits),allow_pickle=False) as efile:
        ids=cfile['case_ids'].tolist()
        if efile['case_ids'].tolist()!=ids or len(set(ids))!=4:raise ValueError('Mixed source shard')
        mid,post,base,gua=[torch.from_numpy(cfile[n]).cuda().bfloat16() for n in ('mid','post','r','gua')]
        out=[]; donor=torch.arange(4,device='cuda')^1
        site=(torch.arange(4,device='cuda'),torch.tensor([qs[i]['token']['read'] for i in ids],device='cuda'))
        dense=mid.new_zeros((4,736,mid.shape[-1]))
        def write(a):
            dense[site]=a
            return post+torch.nn.functional.linear(dense,w)[site]
        if not torch.equal(write(mid),base):raise ValueError('Baseline differs')
        g,u,a=gua.unbind(1);h=torch.nn.functional.silu(g)
        if not torch.equal(h*u,a) or not torch.equal(a[:,3],mid[:,16269]):raise ValueError('Unit identity mismatch')
        r=base.float().cpu().numpy()
        colnorm=float(torch.linalg.vector_norm(w[:,16269].double()))
        for j,case in enumerate(ids):
            q=qs[case];s=source_rows[case];p=q['token']['read']
            if (s['input']!=q['prompt'] or q['family_id']!=s['family_id'] or ids[j^1]!=s['donor'] or
                s['native_file']!=name or s['native_row']!=j or s['write_file']!=edits or s['run_id']!=PARENT or
                s['position']!=p or p!=len(q['token']['ids'])-1 or s['token_id']!=q['token']['ids'][p] or
                not s['free_correct'] or s['missing'] or s['target']!=q['expected']):raise ValueError('Case/source mismatch')
            out.append(dict(case_id=case,source_run=PARENT,run_id=run,source_file=name,native_row=j,donor=s['donor'],
                family_id=q['family_id'],half=folds[q['family_id']],frame=q['frame'],target=s['target'],rival=s['rival'],
                position=p,token_id=s['token_id'],H=float(h[j,3]),U=float(u[j,3]),donor_U=float(u[j^1,3]),arms={}))
        signs=base.new_tensor(np.where(np.arange(base.shape[1])%2,-1,1)).float()
        for arm,exchange in [('G',h[donor,3]*u[:,3]),('U',h[:,3]*u[donor,3]),('GU',a[donor,3])]:
            mixed=mid.clone();mixed[:,16269]=exchange
            d=write(mixed).float()-base.float()
            theoretical=d.roll(137,dims=-1)*signs
            c=(base.float()+theoretical).bfloat16().float()-base.float()
            dn=d.cpu().numpy(); cn=c.cpu().numpy()
            if not np.array_equal(dn,efile[arm]) or not np.array_equal(cn,efile['control_'+arm]):
                raise ValueError('Pointwise reconstruction differs '+name+' '+arm)
            for j,row in enumerate(out):
                prev=source_rows[row['case_id']]['effects'][arm]
                dose=float(d[j].norm()); ctrl=float(c[j].norm())
                match=dose>=.01 and .9*dose<=ctrl<=1.1*dose
                if (not prev['restored'] or match!=prev['matched'] or not np.allclose([dose,ctrl],[prev['dose'],prev['control_dose']],atol=1e-6,rtol=1e-6)):
                    raise ValueError('Original dose gate mismatch')
                ideal=rotated(dn[j].astype(float))
                # Predictors get only the natural background and measured edit, never the control.
                local=features(r[j],ideal); shifted=features(np.roll(r[j],91),ideal)
                delta=float(exchange[j])-float(a[j,3])
                row['arms'][arm]=dict(dose=dose,control=ctrl,ratio=ctrl/dose if dose else None,matched=match,
                    dose_class='tiny' if dose<.01 else 'under' if ctrl<.9*dose else 'over' if ctrl>1.1*dose else 'match',
                    delta_A=delta,linear_dose=abs(delta)*colnorm,local=local,misaligned=shifted,
                    energy=energy(r[j].astype(float),dn[j].astype(float),cn[j].astype(float)),forecasts={})
        return out

def design(arms,model):
    x=np.array([np.log(s['dose']) for s in arms])
    if model=='constant':return np.empty((len(x),0))
    base=np.column_stack((x,x*x))
    return base if model=='dose' else np.column_stack((base,np.array([s[model] for s in arms])))

def fitted(arms,model,classification):
    x=design(arms,model);loc=x.mean(0);sd=x.std(0);sd[sd<1e-10]=1
    x=np.column_stack((np.ones(len(x)),(x-loc)/sd))
    y=np.array([float(not s['matched']) if classification else np.log(s['ratio']) for s in arms])
    penalty=np.eye(x.shape[1]);penalty[0,0]=0
    if classification:
        coef=np.zeros(x.shape[1])
        for _ in range(80):
            p=1/(1+np.exp(-np.clip(x@coef,-40,40)))
            diff=np.linalg.solve((x.T*(p*(1-p)))@x+penalty, x.T@(p-y)+penalty@coef)
            coef-=diff
            if np.linalg.norm(diff)<1e-9:break
        else:raise ValueError('Binary ridge did not converge')
    else:coef=np.linalg.solve(x.T@x+penalty,x.T@y)
    return dict(loc=loc.tolist(),sd=sd.tolist(),coef=coef.tolist())

def predict(arms,model,fit,classification):
    x=(design(arms,model)-fit['loc'])/fit['sd']
    score=np.column_stack((np.ones(len(x)),x))@fit['coef']
    return 1/(1+np.exp(-np.clip(score,-40,40))) if classification else score

def support(pairs):
    return [len({r['family_id'] for r,s in pairs if s['matched']==b}) for b in (False,True)]

def forecast(rows):
    pairs=[(r,s) for r in rows for s in r['arms'].values() if s['dose']>=.01]
    fits={}
    for frame in FRAMES:
        for half in (0,1):
            train=[(r,s) for r,s in pairs if r['frame']!=frame and r['half']!=half]
            test=[(r,s) for r,s in pairs if r['frame']==frame and r['half']==half]
            assert not ({r['family_id'] for r,s in train}&{r['family_id'] for r,s in test})
            key=frame+str(half); fits[key]=dict(support=support(train),models={})
            if min(support(train))<5:continue
            for name in ('constant','dose','local','misaligned'):
                packet={}
                for cls,target in [(True,'risk'),(False,'log_ratio')]:
                    sub=[s for _,s in train if cls or s['ratio']>0]
                    parameters=fitted(sub,name,cls)
                    packet[target]=parameters
                    pred=predict([s for _,s in test],name,parameters,cls)
                    for (_,arm),v in zip(test,pred,strict=True):arm['forecasts'].setdefault(name,{})[target]=float(v)
                fits[key]['models'][name]=packet
    panels={}
    focus=[(r,r['arms']['U']) for r in rows if r['frame']=='form' and r['target']=='黄' and r['rival']=='绿' and r['arms']['U']['dose']>=.01]
    for key,part in [(f,[(r,s) for r,s in pairs if r['frame']==f]) for f in FRAMES]+[('focus',focus)]:
        families=sorted({r['family_id'] for r,s in part})
        result=dict(support=support(part),n=len(part),family_n=len(families),metrics={})
        panels[key]=result
        if min(result['support'])<5 or any('local' not in s['forecasts'] for r,s in part):
            result['missing']='训练或本面板正负类家族不足，或冻结预测覆盖不完整';continue
        for score in ('brier','mae'):
            if score=='mae' and any(s['ratio']<=0 for r,s in part):
                result['metrics'][score]=dict(missing='对照实测剂量为零');continue
            by={}
            for name in ('constant','dose','local','misaligned'):
                error=lambda s:(s['forecasts'][name]['risk']-float(not s['matched']))**2 if score=='brier' else abs(s['forecasts'][name]['log_ratio']-np.log(s['ratio']))
                by[name]=np.array([np.mean([error(s) for r,s in part if r['family_id']==fam]) for fam in families])
            means={k:float(v.mean()) for k,v in by.items()}
            draws=np.random.default_rng(SEED).integers(len(families),size=(40000,len(families)))
            bounds={k:np.quantile((by[k]-by['local'])[draws].mean(1),[.025/12,1-.025/12]).tolist() for k in ('dose','misaligned')}
            result['metrics'][score]=dict(mean=means,ci=bounds,passed=all(means['local']<=.9*means[k] and v[0]>0 for k,v in bounds.items()))
        result['classification_errors']={name:sum((s['forecasts'][name]['risk']>=.5)!=bool(not s['matched']) for _,s in part) for name in ('dose','local','misaligned')}
        result['directions_correct']={name:sum(np.sign(s['forecasts'][name]['log_ratio'])==np.sign(s['ratio']-1) for _,s in part) for name in ('dose','local','misaligned')}
    return dict(fits=fits,panels=panels)

def summary(rows):
    if len(rows)!=256 or len({r['case_id'] for r in rows})!=256:raise ValueError('Incomplete identities')
    by={};focus=[];small={}
    for r in rows:
        for arm,s in r['arms'].items():
            key=' '.join([r['frame'],r['target']+r['rival'],arm])
            bucket=by.setdefault(key,dict(tiny=0,under=0,over=0,match=0))
            bucket[s['dose_class']]+=1
            if key=='form 黄绿 U' and not s['matched']:
                e=s['energy'];share=e['bands']['half']['net']/e['net'] if e['net'] else None
                focus.append(dict(case_id=r['case_id'],direction=s['dose_class'],ratio=s['ratio'],half_share=share,worst=e['worst']))
    if len(focus)!=13 or by['form 黄绿 U']['match']!=19:raise ValueError('Parent focus coverage not reproduced')
    for frame in FRAMES:
        fam={r['family_id']:{} for r in rows if r['frame']==frame}
        for r in rows:
            if r['frame']==frame and r['rival']=='绿':fam[r['family_id']][r['target']]=r
        results=[]
        for members in fam.values():
            y,b=members['黄'],members['蓝']
            def rel(v,w):return abs(v/w) if w else None
            h=rel(y['H'],b['H']);u=rel(y['donor_U']-y['U'],b['donor_U']-b['U']);d=rel(y['arms']['U']['dose'],b['arms']['U']['dose'])
            ok=all(t is not None for t in (h,u,d)) and h<=.10 and d<=.10 and .25<=u<=4
            results.append(dict(case=y['case_id'],reference=b['case_id'],half=y['half'],gate=h,value=u,dose=d,passed=bool(ok)))
        halves=[sum(s['passed'] and s['half']==k for s in results) for k in (0,1)]
        small[frame]=dict(halves=halves,passed=min(halves)>=12 and sum(halves)>=24,rows=results)
    n=sum(v['half_share'] is not None and v['half_share']>=.5 for v in focus)
    return dict(counts=by,half_step=dict(hits=n,passed=n>=10,cases=focus),small_write=small,forecast=forecast(rows))

def analyze(cli):
    plan=read(OUT/'plan.json')
    if plan['entrypoint_sha256']!=file_sha(ENTRY) or plan['acquisition']!=read(SOURCE/'protocol.json')['acquisition'] or plan['acquisition']['model_snapshot']!=SNAPSHOT:raise ValueError('Frozen identity changed')
    proof=cli.request('/runs/'+PARENT+'/receipt?verify=true')
    if proof['receipt_sha256']!=PROOF or not proof['readback_verified'] or proof['plan_sha256']!=digest(read(SOURCE/'protocol.json')):raise ValueError('Source identity mismatch')
    pf=cli.preflight(plan);save(OUT/'preflight.json',pf)
    if not any(x['run_id']==PARENT and x['suggestion']=='reuse_acquisition' for x in pf['matches']) or any(x['suggestion'] in ('already_running','reuse_results') for x in pf['matches']):raise ValueError('Inspect existing studies')
    run='b39-green-dose-'+digest(plan)[:22];dest=checked_dir(OUT/run,128*2**20,operation='剂量误差回顾')
    save(OUT/'registration.json',cli.start(pf,run,'analysis_only','用原生写入和落点格距检验半步舍入能否解释失配，以及逐家族跨问法预测能否优于只看剂量和错位背景。',PARENT))
    known={a['name']:a['sha256'] for a in proof['artifacts']}
    def checked(name):
        path=SOURCE/name
        if file_sha(path)!=known[name]:raise ValueError('Source hash mismatch '+name)
        return path
    save(dest/'source-receipt.json',proof);save(dest/'protocol.json',plan);shutil.copyfile(ENTRY,dest/'test.py')
    roles={'protocol.json':'protocol','test.py':'script','source-receipt.json':'reproducibility','conclusion.json':'results','output.log':'log'}
    report=dict(run_id=run,source_run=PARENT,state='failed',source_receipt=PROOF,evidence='retrospective_unreviewed')
    with (dest/'output.log').open('w',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        try:
            t0=time.monotonic(); print('Verify archive and replay B39 writes only',flush=True)
            qs={q['case_id']:q for q in lines(checked('questions.jsonl'))};s={r['case_id']:r for r in lines(checked('case_results.jsonl'))}
            original=read(checked('conclusion.json'))
            if qs.keys()!=s.keys() or len(qs)!=256 or original['state']!='completed' or not all(v['passed'] for v in original['behavior'].values()):raise ValueError('Parent gates failed')
            shutil.copyfile(SOURCE/'questions.jsonl',dest/'questions.jsonl');roles['questions.jsonl']='questions'
            folds=make_halves(qs); rows=[];torch.set_num_threads(1)
            with GpuLease(),torch.no_grad():
                progress('重演末端剂量',0,64,t0,SimpleNamespace(t=torch));w=read_matrix()
                for i in range(64):
                    rows.extend(run_panel(i,checked,qs,s,w,folds,run))
                    if (i+1)%8==0:progress('重演末端剂量',i+1,64,t0,SimpleNamespace(t=torch))
                del w
            report.update(summary(rows),state='completed',cases=len(rows),arms=3*len(rows))
            with (dest/'case_results.jsonl').open('w',encoding='utf8') as f:
                for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            roles['case_results.jsonl']='case_results'
        except Exception as exc:
            report.update(state='failed',error=repr(exc));traceback.print_exc(file=log)
    save(dest/'conclusion.json',report)
    save(dest/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items()]))
    ack=cli.submit(run,dest/'archive-files.json',report['state'],json.dumps({k:report[k] for k in ('state','run_id','source_run')},ensure_ascii=False))
    if not ack['readback_verified'] or ack['plan_sha256']!=digest(plan):raise ValueError('Source receipt mismatch')
    save(OUT/'closeout.json',dict(run=run,path=str(dest),source=PARENT,state=report['state'],receipt=ack['receipt_sha256'],evidence=ack['evidence_status'],artifacts=len(ack['artifacts'])))
    print(report['state'],run,flush=True)
    if report['state']=='failed':raise RuntimeError(report['error'])

def readback(cli):
    close=read(OUT/'closeout.json');dest=Path(close['path'])
    ack=cli.request('/runs/'+close['run']+'/receipt?verify=true')
    if not ack['readback_verified'] or ack['receipt_sha256']!=close['receipt']:raise ValueError('Invalid current receipt')
    filters=dict(decision='analysis_only',method=METHOD,target='B39/U16269')
    query=cli.request('/runs?'+urlencode(filters))
    if not any(i['id']==close['run'] for i in query['items']):raise ValueError('Official search missed verified run')
    obj=next(a for a in ack['artifacts'] if a['name']=='case_results.jsonl')
    with cli.http.open(Request(cli.base+'/api/test-archive/objects/'+obj['sha256'],headers=cli.auth),timeout=60) as f:blob=f.read(obj['size']+1)
    if blob!=(dest/obj['name']).read_bytes() or hashlib.sha256(blob).hexdigest()!=obj['sha256']:raise ValueError('Downloaded object differs')
    try:
        with cli.http.open(Request(cli.base+'/api/research/workspace/private/archives/phase3133-green-dose',headers=cli.auth),timeout=30) as f:formal=f.status
    except HTTPError as exc:formal=exc.code
    save(OUT/'center-readback.json',dict(receipt=close['receipt'],filters=filters,hits=query['total'],sha=obj['sha256'],cases=len(blob.splitlines()),formal_replay_status=formal))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('freeze','analyze','readback'));p.add_argument('--token-file',type=Path);args=p.parse_args()
    if args.action=='freeze':freeze()
    else:(analyze if args.action=='analyze' else readback)(Client(token_file=args.token_file))
