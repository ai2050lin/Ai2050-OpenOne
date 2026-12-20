"""P4447 frozen metadata and registered CPU-only attribution of protected groups.
freeze never reads real tensors. check binds the two server-verified inputs.
Only run with a reviewed preflight ID. No model code, GPU or edits.
"""
import argparse, gzip, json, os, shutil, time, traceback
from pathlib import Path
from collections import Counter
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
import numpy as np
import p4441_local as parent
import p4443_restore as archive
import p4447_conflicts as core
from p4443_restore import BASE, read, save, file_sha, digest, check_write, need, freeze, Client
from deploy.test_archive_client import runtime_identity,validate_plan

OUT=BASE/'p4447'
SOURCE=parent.SOURCE
PARENT=parent.OUT/'local'
FROZEN=OUT/'guards.rule.json'
PLAN=OUT/'guards.plan.json'
CODE=[Path(k).resolve() for k in (__file__,core.__file__,core.whole.__file__,parent.__file__,
      core.bounds.__file__,archive.__file__,parent.HERE/'p4429_prepare.py')]
SECONDS=1800
RULE=(
    'Development geometry only. P4440 whole and anonymous rows have gold=-1. They guard original response, '
    'never contribute accuracy or stand for a correct whole colour. No behavioural or editing claims. '
    'For each P4441 pooled fact (six named objects x skin/flesh x five sites), use all four form/order '
    'variants as targets with one unchanged pooled power-of-two input denominator for all masks. '
    'Compare exact one-coordinate vs multi-coordinate local feasibility, gain>=1, absolute spill<=1/10, '
    'coefficient L1<=16. Test all 16 masks of other part (4), whole (4), other named (228), anonymous (8). '
    'Reuse verified P4441 full-pool proofs. Nested feasibility can only decrease. Reverify every propagated '
    'bound. No threshold changes. A conflict is inclusion minimal only if excluded by strict upper bound '
    'and every immediate deletion has a witness. Keep all incomparable minima, unresolved cases and '
    'no-guard failures separately. Masks not independent. Additionally test both orientations of 80 '
    'same-frame, same-order triples per site with P4446. No fitted parameters on external variants. '
    'A missing certificate is inconclusive. Do not report constraint groups as causal pathways.'
)

def design():
    base=read(parent.OUT/'analysis.plan.json')
    need(parent.design()==base and digest(base)=='626e0f90179d8966740330e996c1ef435945125da2efd319070767c394191b25',
         'P4441 drift')
    inv=read(archive.OUT/'p4440-inventory.json')
    need(inv['run']==base['analysis']['selection']['parent'] and len(inv['artifacts'])==23,
         'P4440 inventory')
    final=digest(archive.final_for('p4440',inv))
    need(final=='c354fa29043f53952cc55d30f5797fbe35f35148b6c0e7469a8c2f9a4ec0cf9f','source manifest drift')
    return dict(schema='p4447_constraints_v1',criteria=RULE,groups=list(core.GROUPS),
                source=dict(run=inv['run'],plan=inv['plan'],manifest=final),
                prior_plan=digest(base),acquisition=validate_plan(base)[0],
                expected=dict(triples_per_site=80,orientations=800,pooled=60,masks=960,reuse_full=60),
                scripts={x.name:file_sha(x) for x in CODE},runtime=digest(runtime_identity()),cpu_seconds=SECONDS)

def authenticated(client,rule):
    prev=read(PARENT/'server-receipt.json')
    refs=[rule['source'],dict(run=prev['run_id'],plan=rule['prior_plan'],manifest=prev['manifest_sha256'])]
    need(refs[1]['run'].startswith('p4441-local-'),'not an archived P4441 result')
    for ref,folder,names in [(refs[0],SOURCE,['questions.json','local-fields.json','panel_native.npz','pilot_native.npz']),
            (refs[1],PARENT,['questions.json','case_results.jsonl.gz','witnesses.npz','conclusion.json','reproducibility.json'])]:
        rid=ref['run']
        run=client.request('/runs/'+rid)
        need(run['id']==rid and run['state']=='completed' and digest(run['plan'])==ref['plan']
             and digest(run['final'])==ref['manifest'],'parent not complete')
        if folder==PARENT:
            need(run['source_run_id']==refs[0]['run'] and run['decision']=='analysis_only','P4441 lineage')
        r=client.request('/runs/'+rid+'/receipt?verify=true')
        archive.receipt_ok(r,rid,ref['plan'],ref['manifest'])
        hashes={a['name']:a['sha256'] for a in r['artifacts'] if a['availability']=='uploaded'}
        need(all(file_sha(folder/x)==hashes[x] for x in ['protocol.json',*names]),'receipt mismatch')
    need(file_sha(SOURCE/'questions.json')==file_sha(PARENT/'questions.json') and
         read(PARENT/'conclusion.json')['completed']==180 and
         read(PARENT/'reproducibility.json')['manifest']==refs[0]['manifest'],'incomplete P4441')
    return refs

def bound(rule,refs):
    need(len(refs)==2 and refs[0]==rule['source'] and refs[1]['plan']==rule['prior_plan'],'source binding')
    plan=read(parent.OUT/'analysis.plan.json')
    plan.update(title='P4447 同物部位、整体、异物、匿名保护的最小冲突定位',
        objective='判别一个矩阵在哪些保护组合下无法分别选中四种问法中的同一部位。',
        principle='固定原尺度并复核全约束证明，逐一去掉保护组，分开记录联合冲突和单组冲突。',
        hypothesis='西瓜存在至少一个受检矩阵与部位，只保护另一部位可行，加入整体后即可严格排除。',
        alternatives='目标本身不一致、预算不足、异物或匿名题冲突、只能共同排除或界限不足。',
        criteria=RULE,analysis=dict(method_version='p4447-minimal-conflicts-v1',selection=dict(rule=rule,linked=refs),
          scoring_sha256=digest(RULE),code_sha256=digest(rule['scripts']),required_artifact_roles=['native_field','case_results']))
    need(validate_plan(plan)[0]==rule['acquisition'],'new acquisition forbidden')
    return plan

def check_full(rec,site,name,role,denom,code,full):
    need((rec['site'],rec['noun'],rec['role'],rec['fold'],rec['denominator'])==(site,name,role,'pool',denom)
         and rec['train_targets']==np.flatnonzero(code==0).tolist() and rec['train_guards']==244,'wrong pool')
    need(rec['gain']==full['joint'] and tuple(rec['single'][k] for k in ('index','trained','weight'))==
         tuple(full['single'][k] for k in ('index','gain','weight')),'parent proof drift')

def audit(out,progress):
    q=read(out/'questions.json')
    rows=q['cases']
    keys,ids=core.layout(rows)
    with gzip.open(PARENT/'case_results.jsonl.gz','rt',encoding='utf8') as f:
        prev=[json.loads(line) for line in f]
    data={r['case_id']:r for r in prev}
    need(len(data)==len(prev)==180,'P4441 count')
    tally=Counter()
    hypothesis=[]
    unknown=[]
    n=0
    orientations=0
    with (np.load(PARENT/'witnesses.npz',allow_pickle=False) as z,
          gzip.open(out/'case_results.jsonl.gz','wt',encoding='utf8') as f,
          gzip.open(out/'triads.jsonl.gz','wt',encoding='utf8') as triples):
        for site,mat in parent.native(SOURCE,read(parent.OUT/'analysis.plan.json')):
            x,denom=core.normalize(mat)
            tri=list(core.whole_triads(x,keys))
            need(len(tri)==160,'missing comparisons')
            for tr in tri:
                print(json.dumps(dict(**tr,site=site,denominator=denom)),file=triples)
            triples.flush()
            orientations+=len(tri)
            for i,name in enumerate(parent.NAMES):
                for role in (0,1):
                    tag=f'{site}_{i}_{role}_pool'
                    code=core.partition(rows,ids[name],role)
                    prior={k:z[tag+'_'+k] for k in ('v','alpha','beta')}
                    cases,report,proofs=core.diagnose(x,code,prior,tick=lambda:progress(n,True))
                    check_full(data[tag],site,name,role,denom,code,cases[15])
                    inferred=report['joint']['proved_by_inclusion']
                    left,right=[inferred.get(str(m),cases[m]['joint']['status']) for m in (1,3)]
                    if any(tr['item']==ids[name] and tr['role']==role and tr['result'] for tr in tri):
                        need(right!='witness','conflicting triple vs joint proof')
                    if name=='watermelon':
                        if left=='witness' and right=='excluded':hypothesis.append(tag)
                        elif left!='excluded' and right!='witness':unknown.append(tag)
                    filename='proof_'+tag+'.npz'
                    np.savez_compressed(out/filename,**{f'm{k}_{a}':b for k,v in proofs.items() for a,b in v.items()})
                    for c in cases:tally[c['source'].split('_from_')[0]]+=1
                    print(json.dumps(dict(case_id=tag,site=site,noun=name,role=role,denominator=denom,
                        code=code.tolist(),cases=cases,summary=report,proof_file=filename,
                        sha256=file_sha(out/filename))),file=f,flush=True)
                    n+=1
                    progress(n)
    need(n==60 and orientations==800 and sum(tally.values())==960,'missing result')
    return dict(completed=n,orientations=orientations,mask_provenance=dict(tally),
                hypothesis_matches=hypothesis,unresolved_watermelon=unknown,
                limits='Fixed-input exclusions only. Exposed samples. No labels on whole or anonymous. No edited model.')

def execute(client,pf,plan,refs):
    out=OUT/'audit'
    need(not out.exists(),'inspect prior run first')
    check_write(out,512*2**20)
    rid='p4447-conflicts-'+str(time.time_ns())
    reg=client.start(pf,rid,'analysis_only','复用原尺度与全保护证明，检查不可比的最小冲突组，单列对照另报。',refs[0]['run'])
    need((reg['id'],reg['state'],reg['preflight_id'])==(rid,'running',pf['preflight_id']),'registration')
    start=time.monotonic()
    def progress(n,heartbeat=False):
        now=time.monotonic()
        elapsed=now-start
        if elapsed>SECONDS:raise TimeoutError('CPU budget')
        if heartbeat and now-progress.last<30:return
        progress.last=now
        eta=f'{elapsed*(60-n)/n:.1f}s' if n else 'pending'
        line=f'guard sets {n}/60 elapsed={elapsed:.1f}s ETA={eta}'
        print(line,flush=True)
        with (out/'output.log').open('a',encoding='utf8') as f:print(line,file=f,flush=True)
        check_write(out,32*2**20)
    status='failed'
    summary={}
    try:
        out.mkdir()
        save(out/'registration.json',reg)
        save(out/'preflight.json',pf)
        save(out/'protocol.json',plan)
        save(out/'reproducibility.json',dict(run_id=rid,source=refs,environment=runtime_identity()))
        for p in CODE:shutil.copyfile(p,out/p.name)
        shutil.copyfile(SOURCE/'questions.json',out/'questions.json')
        need(file_sha(out/'questions.json')==plan['dataset']['content_sha256'],'input digest')
        progress(0)
        summary=audit(out,progress)
        status='completed'
    except BaseException as err:
        if isinstance(err,(KeyboardInterrupt,TimeoutError)):status='interrupted'
        summary=dict(error=traceback.format_exc())
        raise
    finally:
        save(out/'conclusion.json',summary)
        roles={'output.log':'log','questions.json':'questions','protocol.json':'protocol','case_results.jsonl.gz':'case_results',
               'triads.jsonl.gz':'derived','reproducibility.json':'reproducibility','conclusion.json':'results'}
        roles.update({p.name:'script' for p in CODE})
        roles.update({p.name:'derived' for p in sorted(out.glob('proof_*.npz'))})
        spec=out/'archive-files.json'
        save(spec,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core')
            for k,v in roles.items() if (out/k).is_file()]))
        desc=json.dumps(summary,ensure_ascii=False)[:7000]
        save(out/'submit-state.json',dict(run_id=rid,status=status,summary=desc))
        receipt=client.submit(rid,spec,status,desc)
        need(receipt['run_id']==rid and receipt['readback_verified'] and receipt['plan_sha256']==digest(plan),'audit receipt')
        if status=='completed':need(receipt['archive_state']=='server_verified','incomplete')
        print(rid,receipt['archive_state'],receipt['readback_verified'],flush=True)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['freeze','check','run'])
    a.add_argument('--token-file',type=Path)
    a.add_argument('--preflight-id')
    opt=a.parse_args()
    check_write(OUT,512*2**20)
    rule=design()
    if opt.action=='freeze':
        freeze(FROZEN,rule)
        print('local rule only',digest(rule))
        return
    need(read(FROZEN)==rule,'rule drift')
    client=Client(token_file=opt.token_file)
    refs=authenticated(client,rule)
    plan=bound(rule,refs)
    freeze(PLAN,plan)
    if opt.action=='check':
        pf=client.preflight(plan)
        save(OUT/('preflight-'+str(time.time_ns())+'.json'),pf)
        print('review matches',pf['preflight_id'])
        return
    found=[r for r in (read(p) for p in OUT.glob('preflight-*.json'))
           if r['preflight_id']==opt.preflight_id and r['plan_sha256']==digest(plan)]
    need(len(found)==1,'review this plan and preflight first')
    pf=found[0]
    need(client.request('/preflights/'+pf['preflight_id'])==pf,'preflight drift')
    need(not any('same_analysis_key' in m['reasons'] and m['state'] in ('completed','running') for m in pf['matches']),
         'prior identical analysis')
    execute(client,pf,plan,refs)

if __name__=='__main__':main()
