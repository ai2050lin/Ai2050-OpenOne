"""P4451. CPU comparison on a verified P4447 parent. No model code.
check uses only frozen metadata. run requires server-verified parents,
a reviewed preflight, and a successful analysis_only registration.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import argparse
import gzip
import json
import shutil
import time
import traceback
from pathlib import Path
import numpy as np

import p4447_guard_plan as prior
import p4450_split as split
import p4451_scores as scores
from p4443_restore import BASE,read,save,digest,file_sha,need,check_write,freeze,Client

OUT=BASE/'p4451'
FIXED=BASE/'p4450/split.rule.json'
SHA='ee06ea8cce71fa1e7abfeb0ad26e5c089a4a3a888df06a3c5710dc8d38e32eb9'
PARENT=prior.OUT/'audit'
CODE=[*prior.CODE,*[Path(x).resolve() for x in (split.__file__,scores.__file__,__file__)]]
PLAN=OUT/'comparison.plan.json'
RULE=(
  'P4450 rule as frozen. 60 exposed development cells. Reuse P4447 mask 15, no baseline refit. '
  'One clipped score vs minimum of two clipped scores. Same 4 targets, other part+whole (8) vs '
  'other named+anonymous (236), all 244 guarded. No index or label in predictions. '
  'All target responses >=1. Final and assigned protected outputs <=0.1. Sum of coefficient L1 norms '
  '<=16 including both branches. Exact rational witness and upper certificate. Only strict upper <1 excludes. '
  'Primary: split passes AND single clip excluded for BOTH B29 watermelon roles. Keep all 60, '
  'negative drift, pre/post clip, parameter counts and norms. No holdout, edit or biological claim. '
  'Selected after P4447. No re-use as unseen confirmation. '
  'Only the assigned two-branch partition is tested. Different widths by site, no causal ranking.')


def design():
    rule=read(FIXED)
    need(file_sha(FIXED)==digest(rule)==SHA,'changed P4450 rule')
    need(all(file_sha(prior.parent.HERE/k)==v for k,v in rule['scripts'].items()),'solver changed')
    parent=prior.design()
    need(parent==read(prior.FROZEN) and digest(parent)==rule['parent_rule'],'parent rule')
    src=read(prior.parent.OUT/'analysis.plan.json')
    scripts={p.name:file_sha(p) for p in CODE}
    src.update(title='P4451 同预算下单路截断和同物、异物两路分工',
       objective='在四个目标和 244 个保护行上区分截断效应与固定分工带来的增益。',
       principle='复用同一矩阵原始有符号证明，逐题核验截断前后数值和两路合计预算。',
       hypothesis='B29 西瓜皮和瓤分别都有双路可行证明且单路截断上界严格小于 1。',
       alternatives='单路截断已足够、固定分工仍失败、仅一侧受益或无法区分。',
       criteria=RULE,analysis=dict(method_version='p4451-fixed-split-v1',
       selection=dict(rule=rule,prior_rule=parent,prior_status='Local P4450 is discovery only. Formal run requires verified receipts.',
                      script_sha256=scripts,runtime=digest(prior.runtime_identity())),
       code_sha256=digest(scripts),scoring_sha256=digest(RULE),
       required_artifact_roles=['native_field','case_results']))
    need(prior.validate_plan(src)[0]==parent['acquisition'],'acquisition mismatch')
    return src


def authenticated(client):
    refs=prior.authenticated(client,read(prior.FROZEN))
    expected=prior.bound(read(prior.FROZEN),refs)
    r=read(PARENT/'server-receipt.json')
    rid=r['run_id']
    need(rid.startswith('p4447-conflicts-') and read(PARENT/'protocol.json')==expected,'wrong parent')
    run=client.request('/runs/'+rid)
    need(run['state']=='completed' and run['id']==rid and run['plan']==expected and
         run['decision']=='analysis_only' and run['source_run_id']==refs[0]['run'],'wrong parent lineage')
    rec=client.request('/runs/'+rid+'/receipt?verify=true')
    prior.archive.receipt_ok(rec,rid,digest(expected),digest(run['final']))
    need(rec==r,'receipt drift')
    hashed={a['name']:a['sha256'] for a in rec['artifacts'] if a['availability']=='uploaded'}
    proofs=[f'proof_{s}_{i}_{j}_pool.npz' for s in prior.parent.SITES for i in range(6) for j in (0,1)]
    for name in ['protocol.json','questions.json','conclusion.json','case_results.jsonl.gz',*proofs]:
        need(file_sha(PARENT/name)==hashed[name],'unverified '+name)
    return refs+[dict(run=rid,plan=digest(expected),manifest=rec['manifest_sha256'])]


def checks(plan,pf,chosen):
    need(plan==read(PLAN)==design() and pf['plan_sha256']==digest(plan)
         and chosen==pf['preflight_id'] and prior.validate_plan(plan)==(pf['acquisition_key'],pf['analysis_key']),
         'wrong plan or preflight')
    need(not any('same_analysis_key' in m['reasons'] and m['state'] in ('completed','running')
                 for m in pf['matches']),'prior identical analysis')


def read_rows(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        yield from map(json.loads,f)


def evaluate(tag,site,name,role,denom,x,rows,code,record,origin,proofs=None):
    """Only the first pass can solve. A second pass reads stored witnesses."""
    need((tag,site,name,role,denom)==tuple(record[k] for k in ('case_id','site','noun','role','denominator'))
         and record['code']==code.tolist() and record['proof_file']=='proof_'+tag+'.npz','identity')
    full=record['cases'][15]
    need(full['mask']==15 and full['source']=='P4441_pool' and full['guards']==244,'guarded parent')
    src=origin/record['proof_file']
    need(file_sha(src)==record['sha256'],'prior proof drift')
    with np.load(src,allow_pickle=False) as z:
        raw={k:z['m15_'+k] for k in ('alpha','beta','v')}
    stats,outputs={},{}
    stats['raw'],outputs['raw']=scores.audit_method(x,code,'raw',full['joint'],raw)
    if proofs is None:
        both=split.candidate(x,code)
        proofs={m+'_'+k:a for m,(_,arrays) in both.items() for k,a in arrays.items()}
    need(set(proofs)=={m+'_'+k for m in scores.METHODS[1:] for k in ('alpha','beta','v')},'proof names')
    for method in scores.METHODS[1:]:
        proof={k:proofs[method+'_'+k] for k in ('alpha','beta','v')}
        guards=[x[code!=0]] if method=='single_clip' else [x[np.isin(code,(1,2))],x[np.isin(code,(4,8))]]
        cert=split.verify(x[code==0],guards,**proof)
        stats[method],outputs[method]=scores.audit_method(x,code,method,cert.record(),proof)
    detail=dict(case_id=tag,site=site,noun=name,role=role,denominator=denom,methods=stats,decision=scores.decision(stats))
    lines=[dict(pool=tag,row=q['case_id'],group=scores.GROUPS[int(code[i])],
                scores={m:outputs[m][i] for m in scores.METHODS}) for i,q in enumerate(rows)]
    return detail,lines,proofs


def cells(origin,source,plan):
    need(file_sha(origin/'questions.json')==file_sha(source/'questions.json')==
         plan['dataset']['content_sha256'],'question identity')
    q=read(source/'questions.json')
    rows=q['cases']
    _,names=prior.core.layout(rows)
    records=list(read_rows(origin/'case_results.jsonl.gz'))
    table={a['case_id']:a for a in records}
    need(len(table)==len(records)==read(origin/'conclusion.json')['completed']==60,'incomplete prior')
    for site,mat in prior.parent.native(source,read(prior.parent.OUT/'analysis.plan.json')):
        x,scale=prior.core.normalize(mat)
        for i,name in enumerate(prior.parent.NAMES):
            for role in (0,1):
                code=prior.core.partition(rows,names[name],role)
                tag=f'{site}_{i}_{role}_pool'
                yield tag,site,name,role,scale,x,rows,code,table[tag],origin


def audit(out,origin,source,plan,tick):
    stats=[]
    with (gzip.open(out/'case_results.jsonl.gz','wt',encoding='utf8') as dest,
          gzip.open(out/'responses.jsonl.gz','wt',encoding='utf8') as stream):
        for args in cells(origin,source,plan):
            record,lines,proofs=evaluate(*args)
            filename='weights_'+record['case_id']+'.npz'
            np.savez_compressed(out/filename,**proofs)
            record.update(proof_file=filename,sha256=file_sha(out/filename))
            print(json.dumps(record),file=dest,flush=True)
            for line in lines:print(json.dumps(line),file=stream)
            stream.flush()
            stats.append(record)
            tick('solve',len(stats))
    need(len(stats)==60,'incomplete groups')
    summary=scores.summary(stats)
    need(summary==recheck(out,origin,source,plan,tick),'serialized summary mismatch')
    return summary


def recheck(out,origin,source,plan,tick):
    stats=[]
    lines=read_rows(out/'responses.jsonl.gz')
    records=read_rows(out/'case_results.jsonl.gz')
    for args,record in zip(cells(origin,source,plan),records,strict=True):
        filename='weights_'+args[0]+'.npz'
        need(record['proof_file']==filename and record['sha256']==file_sha(out/filename),'coefficient file drift')
        with np.load(out/filename,allow_pickle=False) as z:
            row,values,_=evaluate(*args,proofs=dict(z))
        row.update(proof_file=filename,sha256=file_sha(out/filename))
        need(row==record and all(next(lines,None)==v for v in values),'changed summary or response')
        stats.append(record)
        if len(stats)%12==0:tick('audit',len(stats))
    need(len(stats)==60 and next(lines,None) is None,'unexpected row count')
    return scores.summary(stats)

def timer(out,limit):
    start=time.monotonic()
    def tick(stage,n):
        elapsed=time.monotonic()-start
        eta=f'{elapsed*(60-n)/n:.1f}s' if n and stage=='solve' else 'pending'
        line=f'{stage} {n}/60 elapsed={elapsed:.2f}s ETA={eta}'
        print(line,flush=True)
        with (out/'output.log').open('a',encoding='utf8') as log:print(line,file=log,flush=True)
        if elapsed>limit:raise TimeoutError('CPU budget reached')
        check_write(out,32*2**20)
    return tick


def package(out,report,status,rid):
    save(out/'conclusion.json',report)
    roles={'protocol.json':'protocol','questions.json':'questions','case_results.jsonl.gz':'case_results',
           'responses.jsonl.gz':'derived','conclusion.json':'results','output.log':'log',
           'reproducibility.json':'reproducibility','preflight.json':'derived','registration.json':'derived'}
    roles.update({p.name:'script' for p in CODE})
    roles.update({p.name:'derived' for p in sorted(out.glob('weights_*.npz'))})
    save(out/'archive-files.json',dict(schema='research_test_files.v1',files=[
        dict(path=k,role=v,retention='core') for k,v in roles.items() if (out/k).is_file()]))
    state=dict(run_id=rid,status=status,summary=json.dumps(report,ensure_ascii=False)[:7000])
    save(out/'submit-state.json',state)
    return state


def execute(client,pf,plan,links):
    out=OUT/'audit'
    check_write(out,512*2**20)
    need(not out.exists(),'do not overwrite or duplicate')
    rid='p4451-split-'+str(time.time_ns())
    reg=client.start(pf,rid,'analysis_only','同一批题和固定总预算下区分负值截断和分工。复用全部旧有符号证明。',links[0]['run'])
    need((reg['state'],reg['id'],reg['preflight_id'])==('running',rid,pf['preflight_id']),'registration')
    out.mkdir()
    status='failed'
    report={}
    try:
        save(out/'registration.json',reg)
        save(out/'preflight.json',pf)
        save(out/'protocol.json',plan)
        save(out/'reproducibility.json',dict(run_id=rid,parent=links,environment=prior.runtime_identity(),
                 code=plan['analysis']['selection']['script_sha256']))
        tick=timer(out,1800)
        tick('solve',0)
        for p in CODE:shutil.copyfile(p,out/p.name)
        shutil.copyfile(prior.SOURCE/'questions.json',out/'questions.json')
        need(file_sha(out/'questions.json')==plan['dataset']['content_sha256'],'wrong question copy')
        report=audit(out,PARENT,prior.SOURCE,plan,tick)
        need(design()==plan,'runtime identity drift')
        report.update(limits=RULE,source='exposed development',new_acquisitions=0,weights_changed=False)
        status='completed'
    except BaseException as err:
        if isinstance(err,(KeyboardInterrupt,TimeoutError)):status='interrupted'
        report.update(error=traceback.format_exc())
        raise
    finally:
        state=package(out,report,status,rid)
        rec=client.submit(rid,out/'archive-files.json',status,state['summary'])
        need(rec['run_id']==rid and rec['plan_sha256']==digest(plan) and rec['readback_verified'],'receipt')
        if status=='completed':need(rec['archive_state']=='server_verified','incomplete upload')
        print(rid,rec['archive_state'],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['check','run'])
    parser.add_argument('--token-file',type=Path)
    parser.add_argument('--preflight-id')
    args=parser.parse_args()
    check_write(OUT,512*2**20)
    protocol=design()
    freeze(PLAN,protocol)
    client=Client(token_file=args.token_file)
    if args.action=='check':
        pf=client.preflight(protocol)
        save(OUT/('check-'+str(time.time_ns())+'.json'),pf)
        print(pf['preflight_id'],pf['plan_sha256'],len(pf['matches']),len(pf['historical_matches']))
        for m in pf['matches']:
            if set(m['reasons'])&{'same_acquisition_key','same_analysis_key'}:
                print(m['run_id'],m['state'],m['title'],m['reasons'])
        return
    need(args.preflight_id,'review the preflight first')
    saved=[read(f) for f in OUT.glob('check-*.json') if read(f)['preflight_id']==args.preflight_id]
    need(len(saved)==1,'missing or ambiguous preflight')
    pf=saved[0]
    checks(protocol,pf,args.preflight_id)
    need((PARENT/'server-receipt.json').is_file() and (prior.PARENT/'server-receipt.json').is_file(),
         'P4447 and P4441 official receipts required first')
    need(client.request('/preflights/'+args.preflight_id)==pf,'preflight mismatch')
    links=authenticated(client)
    execute(client,pf,protocol,links)


if __name__=='__main__':
    main()
