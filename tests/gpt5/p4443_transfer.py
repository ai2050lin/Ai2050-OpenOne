"""Test transferred write directions without optimization on the external rows.
freeze: metadata only. check: acquire real preflight after four verified sources.
run: requires the reviewed check, fixed protocol and matching archive identity.
"""
import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
import json
import os
from pathlib import Path
import shutil
import time
import traceback

os.environ.update(OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
import numpy as np
import p4441_local as parent
import p4441_write_bounds as bounds
import p4443_dose as dose
import p4443_restore as storage
from p4443_dose import require
from p4443_restore import read,save,BASE,WORK,OUT,file_sha,digest,Client,check_write
from deploy.test_archive_client import validate_plan,runtime_identity

A=WORK/'run-7be320jc'
B=WORK/'run-migp4u9w'
C=parent.SOURCE
D=parent.OUT/'local'
SOURCES=(C,A,B,D)
FIELDS=('read-compact.npz','primary.npz')
FIXED=OUT/'transfer.rule.json'
CODE=[Path(p).resolve() for p in (__file__,dose.__file__,storage.__file__,parent.__file__,bounds.__file__,
                                  parent.HERE/'p4429_prepare.py')]
RULE=(
    'Exposed development only. No model edit or new acquisition. P4440 native answer-column O/down inputs '
    'and P4439 sham recomputation are different acquisition boundaries. Reject ID, snapshot or column drift. '
    'Keep both versions separate and also require every row in the union. Watermelon skin and flesh separately. '
    'For each of five predeclared matrices use each P4441 training direction (form0, form1, pool), '
    'including the best single column. Do not refit or renormalize outside the training fold. '
    'Primary: every target >=1, every absolute guard <=1/10 and L1 <=16 on original training scale, '
    'including held form and both external versions (both name languages and frames). '
    'Require both form directions at the same site for each part, and both parts there for a shared candidate. '
    'Pool is descriptive only. Secondary: attenuate eligible directions by reciprocal training minimum. '
    'Also report exact positive-dose feasibility on all rows as a retrospective exclusion only. '
    'Identify each signed rectangle over two named objects, skin/flesh at fixed frame and order, '
    'and largest positive/negative terms, threshold 7/10 necessary only. '
    'Report failures, ties and negative leakage. No inference on correct colours or independent objects.'
)
def design():
    p=read(BASE/'p4440/food.plan.json')
    prev=read(parent.OUT/'analysis.plan.json')
    require(digest(prev)=='626e0f90179d8966740330e996c1ef435945125da2efd319070767c394191b25'
            and parent.design()==prev,'P4441 configuration drift')
    ref=read(OUT/'p4440-inventory.json')
    early=read(OUT/'p4439-inventory.json')
    b=read(B/'server-receipt.json')
    storage.receipt_ok(b,'routine-run-migp4u9w-1797612734566782800',
                       'fab57c2b44c8195ce6b33c557f684d68c3de0b0c0f4ac1dcca4dde0aa85712f8',
                       'ea3ec50341f5c0a326ed6b78afa665193dade547b87c53ab009e2abf32ff1f1a')
    sources=[]
    for path,meta,tag in ((C,ref,'p4440'),(A,early,'p4439'),(B,b,None)):
        plan=read(path/'protocol.json')
        if tag:
            rid,sha,m=meta['run'],meta['plan'],digest(storage.final_for(tag,meta))
        else:
            rid,sha,m=b['run_id'],b['plan_sha256'],b['manifest_sha256']
        require(digest(plan)==sha,'plan mismatch')
        for k in ('model_snapshot','tokenizer_sha256','model_id','precision'):
            require(plan['acquisition'][k]==p['acquisition'][k],k+' drift')
        for k in ('heads','units','colors'):
            require(plan['analysis']['selection'][k]==p['analysis']['selection'][k],k+' drift')
        if path in (A,B):
            require(plan['analysis']['selection']['arms'][0]=='sham','unrecognized baseline')
        sources.append(dict(run=rid,plan=sha,manifest=m))
    return dict(schema='p4443_exposed_transfer_v1',criteria=RULE,sources=sources,parent_plan=digest(prev),
                parent_acquisition=validate_plan(p)[0],runtime=digest(runtime_identity()),cpu_seconds=900,
                expected=dict(rows=1048,targets=12,guards=1036,candidates=60,rectangles_per_candidate=76),
                scripts={x.name:file_sha(x) for x in CODE})

def authenticated_sources(client,rule):
    d=read(D/'server-receipt.json')
    sources=rule['sources']+[dict(run=d['run_id'],plan=rule['parent_plan'],manifest=d['manifest_sha256'])]
    require(d['run_id'].startswith('p4441-local-'),'wrong input')
    names=[['questions.json','local-fields.json','panel_native.npz','pilot_native.npz'],
           ['questions.json',FIELDS[0]],['questions.json',FIELDS[1]],
           ['questions.json','witnesses.npz','case_results.jsonl.gz','conclusion.json','reproducibility.json']]
    for path,ref,files in zip(SOURCES,sources,names,strict=True):
        rid=ref['run']
        run=client.request('/runs/'+rid)
        require(run['id']==rid and run['state']=='completed' and digest(run['final'])==ref['manifest']
                and digest(run['plan'])==ref['plan'],'unverified parent state')
        if path==D:
            require(run['source_run_id']==sources[0]['run'] and run['decision']=='analysis_only',
                    'witness lineage')
        r=client.request('/runs/'+rid+'/receipt?verify=true')
        storage.receipt_ok(r,rid,ref['plan'],ref['manifest'])
        hashes={v['name']:v['sha256'] for v in r['artifacts'] if v['availability']=='uploaded'}
        require(all(file_sha(path/k)==hashes[k] for k in files+['protocol.json']),'source bytes changed')
    return sources

def bound_plan(rule,sources):
    require(len(sources)==4 and sources[:3]==rule['sources'] and
            sources[3]['plan']==rule['parent_plan'],'bind four verified sources')
    p=read(parent.OUT/'analysis.plan.json')
    p.update(title='P4443 西瓜皮与瓤固定写入方向的跨题保护',
             objective='两版外部题中同时保持目标响应、保护同物其他部位与异物。',
             principle='复用已冻结方向及原问尺度，逐行精确核算，不使用外部题训练。',
             hypothesis='在同一候选矩阵，两个训练方向都能在两套旧题和母件上守住皮与瓤的各自约束。',
             alternatives='剂量、旧题措辞、重算边界、物名整体响应、同色漂移或部位混淆。',
             criteria=RULE,analysis=dict(method_version='p4443-dose-v1',
                 selection=dict(rule=rule,linked=sources,base_cases=248,external_cases=[400,400]),
                 scoring_sha256=digest(RULE),code_sha256=digest(rule['scripts']),
                 required_artifact_roles=['native_field','case_results']))
    require(validate_plan(p)[0]==rule['parent_acquisition'],'reuse key mismatch')
    return p

def addresses(site,cfg):
    if site=='b34':
        return ['B34/U'+str(u) for u in cfg['units']]
    return [f'B{b}/H{h}/D{j}' for b,h in cfg['heads'] if site=='b'+str(b) for j in range(128)]

def extras(path,name,site,width):
    with np.load(path/name,allow_pickle=False) as z:
        a=z[site if site=='b34' else 'head_'+site[1:]]
    require(a.dtype==np.uint16 and a.shape==(400,width),'external tensor')
    return (a.astype(np.uint32)<<16).view(np.float32)

def labels(rows,role,colors,split):
    core,left,right=rows
    blocks=dict(train=[],v1=[],v2=[])
    if split!='pool':
        blocks['held']=[]
    ids=[]
    groups=[]
    for i,r in enumerate(core):
        ids.append('fruit/'+r['case_id'])
        if r['noun']=='watermelon':
            g='target' if r['role']==role else 'whole' if r['role']==2 else 'other_part'
        else:
            g='fruit_control'
        groups.append(g)
        blocks['train' if split=='pool' or r['form']==split else 'held'].append(i)
    for name,ext in [('v1',left),('v2',right)]:
        for r in ext:
            blocks[name].append(len(ids))
            ids.append(name+'/'+r['case_id'])
            groups.append(dose.external_group(r,role,colors))
        for g in ('target','other_part','seeds','whole','spinach'):
            subset=[r for r,i in zip(ext,blocks[name]) if groups[i]==g]
            require(len(subset)==4 and {(r['language'],r['frame']) for r in subset}==
                    {(lang,f) for lang in ('en','zh') for f in (0,1)},'incomplete external group '+g)
    require(len(ids)==1048 and len(set(ids))==1048 and groups.count('target')==12,'case coverage')
    return groups,ids,blocks

def corners(core,role):
    lookup={(r['item'],r['form'],r['order'],r['role']):i for i,r in enumerate(core)}
    require(len(lookup)==248 and all((r['item']==0)==(r['noun']=='watermelon') for r in core),
            'missing or ambiguous reference')
    for f in (0,1):
        for order in ('NP','PN'):
            for b in range(1,20):
                yield [lookup[i,f,order,j] for i in (0,b) for j in (role,1-role)]

def recover(site,split,role,core,truth,z,record):
    x,labels0=core
    groups,_,blocks=labels0
    key=f'{site}_0_{role}_{split}'
    r=record[key]
    require((r['site'],r['noun'],r['role'],r['fold'])==(site,'watermelon',role,split),'solution ID')
    tr=blocks['train']
    pos=[j for j in tr if groups[j]=='target']
    neg=[j for j in tr if groups[j]!='target']
    require(pos==r['train_targets'] and len(neg)==r['train_guards'],'training membership')
    den=r['denominator']
    import math
    peak=float(np.max(abs(x[tr])))
    require(den==(2.**math.ceil(math.log2(peak)) if peak else 1.),'denominator')
    t,p=x[pos]/den,x[neg]/den
    v,alpha,beta=[z[key+'_'+s] for s in ('v','alpha','beta')]
    proof=bounds.verify(t,p,v,alpha,beta,dose.CAP,dose.EPS)
    require(proof.record()==r['gain'],'witness changed')
    a,j,w=bounds.best_coordinate(t,p,dose.CAP,dose.EPS)
    baseline=dict(index=j,trained=str(a),weight=str(w))
    require(all(r['single'][k]==u for k,u in baseline.items()),'baseline changed')
    if split!='pool':
        held=blocks['held']
        test=x[[i for i in held if groups[i]=='target']]/den
        guards=x[[i for i in held if groups[i]!='target']]/den
        for label,coef,scale in [('joint',v,proof.scale),('single',np.eye(1,len(v),j)[0]*np.sign(float(w)),abs(w))]:
            gain,spill,_=bounds.evaluate_fixed(test,guards,coef,scale)
            old=r['held'] if label=='joint' else r['single']['held']
            require((str(gain),str(spill))==(old['minimum'],old['maximum_abs']),'held values changed')
    single=np.zeros(len(v))
    single[j]=1. if w>0 else -1.
    return (truth/den,[('joint',v,proof.scale,proof.lower),('single',single,abs(w),a)])

def shared_sites(passes):
    return {m:[site for site in parent.SITES if all(passes[site,role,f,m] for role in (0,1) for f in (0,1))]
            for m in ('joint','single')}

def audit(folder,progress,refs):
    require(read(D/'conclusion.json')['completed']==180 and file_sha(C/'questions.json')==file_sha(D/'questions.json')
            and read(D/'reproducibility.json')['manifest']==refs[0]['manifest'],'unverified P4441 solutions')
    questions=[read(src/'questions.json') for src in (C,A,B)]
    rows=[q['cases'] for q in questions]
    require(list(map(len,rows))==[248,400,400],'row counts')
    for path,q in zip((C,A,B),questions):
        p=read(path/'protocol.json')
        require(q['snapshot']==questions[0]['snapshot'] and digest(q)==p['dataset']['content_sha256']
                and digest([r['ids'] for r in q['cases']])==p['acquisition']['inputs_sha256'],'source inputs')
        for field in ('heads','units','colors'):
            require(q['design'][field]==p['analysis']['selection'][field],'column identity')
    for l,r in zip(rows[1],rows[2],strict=True):
        require(all(l[k]==r[k] for k in ('fid','noun','language','frame','query','gold','purpose')),'alias label drift')
    save(folder/'questions.json',dict(fruit=questions[0],v1=questions[1],v2=questions[2]))
    with gzip.open(D/'case_results.jsonl.gz','rt',encoding='utf8') as f:
        data=[json.loads(line) for line in f]
    records={r['case_id']:r for r in data}
    require(len(records)==len(data)==180,'missing solutions')
    base=read(parent.OUT/'analysis.plan.json')
    cfg=questions[0]['design']
    passes={}
    n=0
    counts=Counter()
    with (np.load(D/'witnesses.npz',allow_pickle=False) as z,
          gzip.open(folder/'case_results.jsonl.gz','wt',encoding='utf8') as f,
          gzip.open(folder/'directions.jsonl.gz','wt',encoding='utf8') as detail):
        for site,x in parent.native(C,base):
            cols=addresses(site,cfg)
            require(x.shape==(248,len(cols)),'wrong source width')
            all_x=np.vstack([x]+[extras(root,k,site,len(cols)) for root,k in zip((A,B),FIELDS)]).astype(float)
            for role in (0,1):
                rects=list(corners(rows[0],role))
                for split in ('pool',0,1):
                    lookup=labels(rows,role,cfg['colors'],split)
                    groups,ids,blocks=lookup
                    matrix,candidates=recover(site,split,role,(all_x[:248],lookup),all_x,z,records)
                    for method,v,scale,lower in candidates:
                        key=f'{site}_{role}_{split}_{method}'
                        scores,norm=dose.responses(matrix,v,scale)
                        rep=dose.compare(scores,groups,ids,blocks,norm)
                        require(F(rep['blocks']['train']['minimum'])==lower,'trained gain drift')
                        rectangles=[dose.rectangle(matrix,v,scale,j,scores,cols) for j in rects]
                        require(len(rectangles)==76 and (not rep['all']['fixed'] or
                                all(r['passes_necessary'] for r in rectangles)),'rectangle consistency')
                        passes[site,role,split,method]=rep['all']['fixed']
                        group_counts=Counter()
                        for i,case in enumerate(ids):
                            ok=scores[i]>=1 if groups[i]=='target' else abs(scores[i])<=dose.EPS
                            if not ok:
                                group_counts[case.split('/')[0]+'/'+groups[i]]+=1
                            print(json.dumps(dict(direction=key,row=i,case_id=case,group=groups[i],
                                                  value=str(scores[i]),passed=ok)),file=f)
                        print(json.dumps(dict(direction=key,diagnostics=rep,failures=dict(group_counts),
                                              training_divisor=records[f'{site}_0_{role}_{split}']['denominator'],
                                              rectangles=rectangles)),file=detail,flush=True)
                        counts[method+('/pool/' if split=='pool' else '/transfer/')+rep['status']]+=1
                        n+=1
                        if n%4==0:
                            progress(n)
    require(n==60,'incomplete')
    return dict(completed=n,shared_fixed=shared_sites(passes),counts=dict(counts),
                limits='Previously exposed. Sham vs vanilla. Signed local response only. No edited model.')

def execute(client,pf,plan,refs):
    out=OUT/'transfer'
    require(not out.exists(),'inspect prior run')
    check_write(out,128*2**20)
    rid='p4443-transfer-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','复用固定选择方向，核算跨题保护与同一方向的剂量限制。',refs[0]['run'])
    require(record['id']==rid and record['state']=='running','registration')
    start=time.monotonic()
    def progress(n):
        elapsed=time.monotonic()-start
        line=f'{n}/60 elapsed={elapsed:.1f}s ETA={elapsed*(60-n)/max(n,1):.1f}s'
        print(line,flush=True)
        with (out/'output.log').open('a',encoding='utf8') as f:
            print(line,file=f,flush=True)
        check_write(out,32*2**20)
        if elapsed>900:
            raise TimeoutError('time budget')
    status='failed'
    report={}
    try:
        out.mkdir()
        save(out/'registration.json',record)
        save(out/'protocol.json',plan)
        save(out/'preflight.json',pf)
        save(out/'reproducibility.json',dict(run_id=rid,refs=refs,environment=runtime_identity()))
        for file in CODE:
            shutil.copyfile(file,out/file.name)
        progress(0)
        report=audit(out,progress,refs)
        status='completed'
    except BaseException as e:
        if isinstance(e,(KeyboardInterrupt,TimeoutError)):
            status='interrupted'
        report=dict(error=traceback.format_exc())
        raise
    finally:
        save(out/'conclusion.json',report)
        roles={'output.log':'log','conclusion.json':'results','protocol.json':'protocol',
               'case_results.jsonl.gz':'case_results','directions.jsonl.gz':'derived',
               'questions.json':'questions','reproducibility.json':'reproducibility'}
        roles.update({file.name:'script' for file in CODE})
        manifest=out/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[
            dict(path=k,role=v,retention='core') for k,v in roles.items() if (out/k).is_file()]))
        r=client.submit(rid,manifest,status,json.dumps(report,ensure_ascii=False)[:8000])
        print(rid,r['archive_state'],r['readback_verified'],flush=True)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=('freeze','check','run'))
    a.add_argument('--token-file',type=Path)
    a.add_argument('--preflight-id')
    args=a.parse_args()
    check_write(OUT,128*2**20)
    rule=design()
    if args.action=='freeze':
        storage.freeze(FIXED,rule)
        print('rule',digest(rule))
        return
    require(read(FIXED)==rule,'rule drift')
    client=Client(token_file=args.token_file)
    refs=authenticated_sources(client,rule)
    plan=bound_plan(rule,refs)
    storage.freeze(OUT/'transfer.plan.json',plan)
    if args.action=='check':
        pf=client.preflight(plan)
        save(OUT/('preflight-'+str(time.time_ns())+'.json'),pf)
        print('review matches before run',pf['preflight_id'])
        return
    saved=[read(p) for p in OUT.glob('preflight-*.json')]
    match=[p for p in saved if p['preflight_id']==args.preflight_id and p['plan_sha256']==digest(plan)]
    require(len(match)==1,'review a matching check first')
    pf=match[0]
    require(client.request('/preflights/'+pf['preflight_id'])==pf,'unverified preflight')
    require(not any('same_analysis_key' in m['reasons'] and m['state'] in ('running','completed')
                    for m in pf['matches']),'review existing analysis')
    execute(client,pf,plan,refs)
if __name__=='__main__':
    main()
