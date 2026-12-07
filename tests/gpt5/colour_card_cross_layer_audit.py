"""Read the actual native logits and independently reproduce recorded KL, odds and decisions."""
import json
from pathlib import Path
import shutil
from time import monotonic

import mpmath as mp
import numpy as np
from scipy.special import expit,logsumexp
from scipy.stats import binomtest

from green_source_shape_technical import CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,read,readback,save,validate_plan
from white_source_shape_field_preflight import lines


OUT=Path(__file__).resolve().parent/'result/colour_card_cross_layer_intervention_v1'
AUDIT=OUT.parent/'colour_card_cross_layer_stable_kl_v1'
RUN='qwen14-colour-card-cross-layer-stable-kl-v1'
METHOD='colour-card-native-kl-stable-reassessment.v1'
SCRIPT=Path(__file__).resolve()


def reference_kl(x,y):
    """50 decimal digits, grouping repeated native BF16 logit values."""
    with mp.workdps(50):
        u,ix,n=np.unique(x,return_inverse=True,return_counts=True)
        v,m=np.unique(y,return_counts=True)
        dx=np.bincount(ix,weights=x-y)
        ex=[mp.exp(float(s)) for s in u]
        zp=mp.fsum(int(c)*a for c,a in zip(n,ex))
        zq=mp.fsum(int(c)*mp.exp(float(s)) for s,c in zip(v,m))
        return float(mp.log(zq/zp)+mp.fsum(float(d)*a for d,a in zip(dx,ex))/zp)


def kl_nonnegative(logp,logq):
    r=logp-logq
    small=np.abs(r)<1e-4
    v=np.empty_like(r)
    rs=r[small]
    v[small]=rs**2*(.5+rs*(-1/6+rs*(1/24-rs/120)))
    v[~small]=r[~small]+np.expm1(-r[~small])
    if (v<0).any() or not np.isfinite(v).all():
        raise ArithmeticError('Invalid nonnegative relative-entropy summands')
    return (np.exp(logp)*v).sum(axis=1)


def main():
    checked_dir(AUDIT,256*2**20,operation='白灰全词表原值高精度复算')
    location=read(OUT/'run-location.json')
    record=Path(location['record'])
    review=read(record/'review.json')
    receipt=read(record/'server-receipt.json')
    run=location['run_id']
    work=Path(review['scratch'])
    if review['server_run_id']!=run or receipt['run_id']!=run:
        raise ValueError('Routine run mismatch')
    client,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    search=client.request('/runs?method='+METHOD+'&limit=5')
    if search['total'] and not (AUDIT/'registration.json').is_file():
        raise ValueError('Existing stable analysis needs reconciliation')
    current=client.request('/runs/'+run+'/receipt?verify=true')
    if not current['readback_verified'] or current['receipt_sha256']!=receipt['receipt_sha256']:
        raise ValueError('Remote archive verification failed')
    center.request('/api/test-archive/runs/'+run,public=True,expected=401)
    manifest={a['name']:a for a in current['artifacts']}
    for name,a in manifest.items():
        if file_sha(work/name)!=a['sha256'] or (work/name).stat().st_size!=a['size']:
            raise ValueError('Local and remote content address differ for '+name)
    if not (AUDIT/'registration.json').exists():
        plan=read(record/'protocol.json')
        rule=dict(parent_run=run,parent_receipt=current['receipt_sha256'],sources={n:a['sha256'] for n,a in manifest.items()},
            method='FP64 nonnegative KL via sum p (r + expm1(-r)), r=log p - log q, near-zero series; independent 50-decimal partition calculation on the first case of every shard and every arm; require <=1e-14 + 1e-7*KL. Same candidate membership, cases, original endpoint, thresholds and multiple testing. Audit negative FP32 values, actual argmax changes and absolute target probability changes. This is a known numerical failure and a retrospective correction, not a second independent experiment.')
        plan.update(title='白灰四组干预的非负相对熵与 50 位复算',objective='查明高置信输出的负 KL 是否改变原注册判据。',
                    principle=rule['method'],hypothesis='全词表精度校正可复现合法 KL，并可能改变原候选和对照的排序。',
                    alternatives='归档精度、记录错位或统计重算错误；按同一 BF16 输出和独立高精度公式排查。',
                    criteria='所有 1296 个条件按固定公式复算；逐分片高精度对照；沿用原行为门、效应门和多重校正。')
        plan['analysis']=dict(method_version=METHOD,code_sha256=file_sha(SCRIPT),scoring_sha256=digest(rule),selection=rule,
            required_artifact_roles=['results','case_results','script','questions','log','protocol','reproducibility'])
        validate_plan(plan)
        check=client.preflight(plan)
        if not any(a['run_id']==run and 'same_acquisition_key' in a['reasons'] for a in check['matches']):
            raise ValueError('Mismatched intervention lineage')
        save(AUDIT/'preflight.json',check)
        save(AUDIT/'protocol.json',plan)
        save(AUDIT/'centre-search.json',search)
        reg=client.start(check,RUN,'analysis_only','原 FP32 KL 含负值；复用所有真实干预输出，校正数值计算。',run)
        if reg['plan_sha']!=digest(plan):
            raise ValueError('Registration identity differs')
        save(AUDIT/'registration.json',reg)
    if file_sha(SCRIPT)!=read(AUDIT/'protocol.json')['analysis']['code_sha256']:
        raise ValueError('Stable analysis has changed')
    rows={r['case_id']:r for r in lines(work/'case_results.jsonl')}
    qs={q['case_id']:q for q in lines(OUT/'questions.jsonl')}
    if len(qs)!=144 or len(rows)!=len(lines(work/'case_results.jsonl')):
        raise ValueError('Case identity mismatch')
    evidence={}
    errors=dict(kl=0.,odds=0.,high_precision=0.)
    high_precision_checks=[]
    negatives=0
    checked=0
    start=monotonic()
    for f in sorted(k for k,a in manifest.items() if a['role']=='native_field'):
        center.request('/api/test-archive/objects/'+manifest[f]['sha256'],public=True,expected=401)
        with np.load(work/f,allow_pickle=False) as fields:
            ids=fields['case_ids'].tolist()
            if len(set(ids))!=len(ids) or set(ids)&evidence.keys() or not set(ids)<=rows.keys():
                raise ValueError('Repeated or missing native sample')
            clean=(fields['clean'].astype(np.uint32)<<16).view(np.float32).astype(np.float64)
            logp=clean-logsumexp(clean,axis=1,keepdims=True)
            for key in ids:
                evidence[key]={}
            for arm in (k for k in fields.files if k!='case_ids'):
                raw=fields[arm]
                if raw.dtype!=np.uint16 or raw.shape!=(len(ids),151936):
                    raise ValueError('Native full-vocabulary geometry mismatch')
                z=(raw.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
                logq=z-logsumexp(z,axis=1,keepdims=True)
                kl=kl_nonnegative(logp,logq)
                ref=reference_kl(clean[0],z[0])
                er=abs(float(kl[0])-ref)
                errors['high_precision']=max(errors['high_precision'],er)
                high_precision_checks.append(dict(case=ids[0],arm=arm,fp64=float(kl[0]),decimal50=ref))
                if er>1e-14+1e-7*ref:
                    raise ValueError('50-digit reference failed')
                for i,key in enumerate(ids):
                    saved=rows[key]['arms'][arm]
                    negatives+=int(saved['kl']<0)
                    tokens=qs[key]['answer_ids']
                    mask=np.zeros(z.shape[1],bool)
                    mask[tokens]=True
                    odds=float(logsumexp(z[i,mask])-logsumexp(z[i,~mask]))
                    errors['kl']=max(errors['kl'],abs(kl[i]-saved['kl']))
                    errors['odds']=max(errors['odds'],abs(odds-saved['log_odds']))
                    if np.argmax(z[i])!=saved['top_id'] or (arm=='clean' and rows[key]['correct']!=(saved['top_id'] in tokens)):
                        raise ValueError('Actual first-token identity differs')
                    evidence[key][arm]=(odds,float(kl[i]))
                    checked+=1
        print(f'Checked full native rows {len(evidence)}/{len(rows)}, elapsed {monotonic()-start:.1f}s',flush=True)
    if evidence.keys()!=rows.keys() or errors['odds']>5e-5:
        raise ValueError(f'Numerical replay failed: {errors}')
    conclusion=read(work/'conclusion.json')
    decisions={}
    if conclusion.get('complete'):
        bykey={(r['family'],r['frame'],r['task']):key for key,r in rows.items()}
        families=[f for f in sorted({r['family'] for r in rows.values()})
                  if all(rows[bykey[f,k,t]]['correct'] for k in (0,1) for t in ('white','gray','shape'))]
        if sorted(families)!=sorted(conclusion['qualified']):
            raise ValueError('Joint behavioral gate mismatch')
        for g,reported in conclusion['groups'].items():
            target=g.split('-')[0]
            def quantities(f,frame,task,arm):
                obs=evidence[bykey[f,frame,task]]
                return obs['clean'][0]-obs[arm][0],obs[arm][1]
            pairs={k:[] for k in ('control','shape')}
            gate=len(families)>=20
            details=[]
            for f in families:
                d=np.array([quantities(f,i,target,g)[0] for i in (0,1)])
                pairs['control'].append(np.mean(d-[quantities(f,i,target,'control-'+g)[0] for i in (0,1)]))
                pairs['shape'].append(np.mean(d-[quantities(f,i,'shape',g)[0] for i in (0,1)]))
            for i in (0,1):
                if families:
                    pain=np.array([quantities(f,i,target,g) for f in families])
                    control=np.array([quantities(f,i,target,'control-'+g) for f in families])
                    gate=gate and np.median(pain[:,0])>=.5 and np.median(pain[:,1])>np.median(control[:,1])
                    if abs(np.median(pain[:,0])-reported['frames'][i]['median_damage'])>1e-4:
                        raise ValueError('Frame effect mismatch')
                    rowids=[bykey[f,i,target] for f in families]
                    dprob=[expit(-evidence[k][g][0])-expit(-evidence[k]['clean'][0]) for k in rowids]
                    odds0=[evidence[k]['clean'][0] for k in rowids]
                    details.append(dict(median_damage=float(np.median(pain[:,0])),median_KL=float(np.median(pain[:,1])),
                        median_control_damage=float(np.median(control[:,0])),median_control_KL=float(np.median(control[:,1])),
                        median_probability_drop=float(np.median(dprob)),median_clean_probability=float(np.median(expit(odds0)))))
            pvalues=[]
            for test in pairs.values():
                diff=np.asarray(test)
                n=np.count_nonzero(diff)
                p=binomtest(np.sum(diff>0),n,.5,alternative='greater').pvalue if n else 1.
                gate=gate and p*8<=.05
                pvalues.append(min(1.,float(p)*8))
            decisions[g]=dict(stable_pass=bool(gate),original_pass=reported['passed'],frames=details,
                adjusted_p_control_shape=pvalues,all_task_top1_flips=sum(r['arms'][g]['top_id']!=r['arms']['clean']['top_id'] for r in rows.values()))
    assert_closed(center)
    save(AUDIT/'conclusion.json',dict(run=run,rows=len(rows),distributions=checked,max_abs_error=errors,
        fp32_negative_count=negatives,high_precision_n=len(high_precision_checks),decisions=decisions,server_state=current['archive_state'],server_sha256=current['receipt_sha256'],
        all_local_artifacts_match_server=True,server_rehashed_objects=True,anonymous_access=401,
        verifier_sha256=file_sha(Path(__file__)),cpu_seconds=round(monotonic()-start,1)))
    save(AUDIT/'precision-checks.json',high_precision_checks)
    with (AUDIT/'case_results.jsonl').open('w',encoding='utf-8') as stream:
        for key,row in evidence.items():
            print(json.dumps(dict(case_id=key,family=qs[key]['family'],frame=qs[key]['frame'],task=qs[key]['task'],
                  odds_kl=row,old_kl={k:v['kl'] for k,v in rows[key]['arms'].items()})),file=stream)
    shutil.copyfile(record/'questions.jsonl',AUDIT/'questions.jsonl')
    shutil.copyfile(SCRIPT,AUDIT/SCRIPT.name)
    (AUDIT/'runtime.log').write_text(f'{checked} distributions on {len(rows)} native prompts; {len(high_precision_checks)} 50-digit comparisons.\n',encoding='utf-8')
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','runtime.log':'log',
           'protocol.json':'protocol',SCRIPT.name:'script'}
    roles.update(dict.fromkeys(('preflight.json','registration.json','centre-search.json','precision-checks.json'),'reproducibility'))
    audit_manifest=AUDIT/'archive-files.json'
    save(audit_manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in roles.items()]))
    rr=read(AUDIT/'server-receipt.json') if (AUDIT/'server-receipt.json').exists() else client.submit(RUN,audit_manifest,'completed','固定原实验判据的 BF16 输出稳定 KL 与独立精度核验。')
    readback(center,AUDIT,RUN,rr)
    print('Verified',run,len(rows),checked,decisions,flush=True)


if __name__=='__main__':
    main()
