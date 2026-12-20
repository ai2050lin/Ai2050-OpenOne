"""P4441 optional analysis-only protocol. Freeze metadata without opening activations.
Real analysis always requires a verified P4440 parent, fresh preflight and run ID.
"""
import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
os.environ.update(OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
import numpy as np
import p4441_write_bounds as bounds
from p4429_prepare import ROOT, HERE, read, save, check_write, digest, file_sha
from deploy.test_archive_client import Client, runtime_identity, validate_plan

BASE = HERE/'result'
SOURCE = BASE/'routine-work/run-ha0p98yt'
OUT = BASE/'p4441'
SOLVER = Path(bounds.__file__).resolve()
CODE = Path(__file__).resolve()
NAMES = ('watermelon','kiwifruit','longan','mangosteen','Granny Smith apple','McIntosh apple')
SITES = ('b28','b29','b30','b32','b34')
BUDGET = 16
EPS = F(1,10)
RULE = (
    'Development only. Six previously selected items, skin and flesh, both orders. '
    'No claims of semantic correctness, independent confirmation or actual editing. '
    'At each of five native answer-position inputs separately (selected columns of one O or down matrix), '
    'divide all rows by a single power of two rounded up from the training peak absolute input. No centring. '
    'Maximize minimum signed local response with coefficient L1 <=16, guard absolute response <=1/10. '
    'Threshold 1, exact primal and dual checks with recorded binary64 coefficients. '
    'All four targets against all 244 other rows is an optimistic in-pool limit. '
    'Each training form separately has 2 targets and 122 guards; evaluate unchanged on the opposite form. '
    'Both transfers required. Include the best single coordinate under the same budget. '
    'A dual bound strictly below one excludes only that local criterion. Report every site. No layer search.'
)

def design():
    # Only frozen protocol and provenance metadata; no observation files read here.
    src = read(BASE/'p4440/food.plan.json')
    ref = read(BASE/'p4440/local-check.json')
    if digest(src) != ref['plan'] or ref['run'] != 'routine-run-ha0p98yt-1797613840603485300':
        raise ValueError('source mismatch')
    cols = src['analysis']['selection']
    identity = dict(parent=ref['run'], parent_plan=ref['plan'],
                    native_manifest=ref['sha256']['local-fields.json'], names=list(NAMES),
                    sites=list(SITES), heads=cols['heads'], units=cols['units'],
                    budget=BUDGET, leak=str(EPS), min_gain=1, CPU_limit_s=1800,
                    runtime=digest(runtime_identity()))
    analysis = dict(method_version='p4441-fixed-input-write-bounds-v1',
                    code_sha256=digest([file_sha(CODE),file_sha(SOLVER)]),
                    scoring_sha256=digest(RULE), selection=identity,
                    required_artifact_roles=['native_field','case_results'])
    plan = {k:src[k] for k in ('schema','kind','domains','family_ids','dataset','acquisition')}
    plan.update(title='P4441 单矩阵写入的目标与保护边界',
                objective='检查六个已知物名的内外部位能否在局部写入量上分离。',
                principle='固定输入与列范围，用线性规划求下界和对偶上界。只复用已存数据。',
                hypothesis='至少一个受检矩阵能在两种部位措辞间双向迁移并压低全部保护行的绝对写入量。',
                alternatives='措辞依赖、只有身份信息、同物部位泄漏、交互不足或预算过小。',
                criteria=RULE, analysis=analysis)
    if validate_plan(plan)[0] != validate_plan(src)[0]:
        raise ValueError('analysis must reuse the exact acquisition')
    return plan

def linear_case(x, train, test, target):
    # A single scale per site and fold. Do not fit to test features.
    peak = float(np.abs(x[train]).max())
    scale = 2.0**math.ceil(math.log2(peak)) if peak else 1.
    z = x.astype(np.float64)/scale
    pos, neg = np.flatnonzero(train & target), np.flatnonzero(train & ~target)
    t, p = z[pos], z[neg]
    cert, raw = bounds.solve(t,p,BUDGET,EPS)
    single, j, val = bounds.best_coordinate(t,p,BUDGET,EPS)
    if single > cert.upper:
        raise ArithmeticError('inconsistent coordinate baseline')
    rec = dict(denominator=scale, gain=cert.record(), single=dict(index=j, trained=str(single), weight=str(val)),
               train_targets=pos.tolist(), train_guards=len(neg))
    if test is not None:
        held = np.flatnonzero(test & ~target)
        gain, leak, peak_row = bounds.evaluate_fixed(z[test & target],z[held],raw['v'],cert.scale)
        low = min(F(float(v))*val for v in z[test & target,j])
        spill = max(abs(F(float(v))*val) for v in z[held,j])
        rec['held'] = dict(minimum=str(gain), maximum_abs=str(leak), worst=int(held[peak_row]),
                           passed=bool(cert.lower>=1 and gain>=1 and leak<=EPS))
        rec['single']['held'] = dict(minimum=str(low), maximum_abs=str(spill),
                                     passed=bool(single>=1 and low>=1 and spill<=EPS))
    return rec, raw

def native(src, plan):
    index=read(src/'local-fields.json')
    expected=plan['analysis']['selection']['native_manifest']
    if file_sha(src/'local-fields.json') != expected:
        raise ValueError('native manifest mismatch')
    paths = [src/(k+'_native.npz') for k in ('pilot','panel')]
    for path in paths:
        if file_sha(path) != next(a['sha256'] for a in index['files'] if a['name']==path.name):
            raise ValueError('native activation checksum mismatch')
    with np.load(paths[0],allow_pickle=False) as a, np.load(paths[1],allow_pickle=False) as b:
        for site in SITES:
            width=51 if site=='b34' else 128*sum(layer==int(site[1:]) for layer,_ in plan['analysis']['selection']['heads'])
            if a[site].shape!=(48,width) or b[site].shape!=(200,width):
                raise ValueError('unexpected column set')
            x=np.concatenate([a[site],b[site]])
            if x.dtype!=np.uint16:
                raise TypeError('expected BF16 bits')
            z=(x.astype(np.uint32)<<16).view(np.float32)
            if not np.isfinite(z).all():
                raise ArithmeticError('nonfinite features')
            yield site,z

def audit(folder,plan,progress):
    q=read(folder/'questions.json')
    rows=q['cases']
    form=np.asarray([v['form'] for v in rows])
    if len(rows)!=248 or np.sum(form==0)!=124 or np.sum(form==1)!=124:
        raise ValueError('unexpected fold sizes')
    proofs={}; table={}; done=0
    start=time.monotonic()
    with gzip.open(folder/'case_results.jsonl.gz','wt',encoding='utf-8') as file:
        for site,x in native(SOURCE,plan):
            stats=Counter()
            for name in NAMES:
                for role in (0,1):
                    target=np.asarray([v['noun']==name and v['role']==role for v in rows])
                    if {(r['form'],r['order']) for r,ok in zip(rows,target) if ok}!={(u,o) for u in (0,1) for o in ('NP','PN')} or target.sum()!=4:
                        raise ValueError('target set mismatch')
                    transfer=[]; one=[]
                    for split in ('pool',0,1):
                        if time.monotonic()-start>1800:
                            raise TimeoutError('CPU budget reached')
                        train=np.ones(len(rows),bool) if split=='pool' else form==split
                        rec, raw = linear_case(x,train,None if split=='pool' else ~train,target)
                        key=f'{site}_{NAMES.index(name)}_{role}_{split}'
                        for k,v in raw.items():proofs[key+'_'+k]=v
                        rec.update(case_id=key,site=site,noun=name,role=role,fold=split)
                        if split=='pool':
                            stats['pool_'+rec['gain']['status']]+=1
                        else:
                            transfer.append(rec['held']['passed'])
                            one.append(rec['single']['held']['passed'])
                        print(json.dumps(rec),file=file,flush=True)
                        done+=1
                        if done%6==0 or time.monotonic()-progress.last>40:progress(done)
                    stats['both_transfers']+=int(all(transfer))
                    stats['single_both_transfers']+=int(all(one))
            table[site]=dict(stats)
            np.savez_compressed(folder/'witnesses.npz',**proofs)
    return dict(sites=table,per_site_targets=12,completed=done,
                limits='Comparison of fixed matrix inputs at answer position. No edited model. Previously exposed families.')

def execute(plan,client,pf):
    source=plan['analysis']['selection']['parent']
    receipt=client.request('/runs/'+source+'/receipt?verify=true')
    if (receipt.get('run_id')!=source or not receipt.get('readback_verified') or
        receipt.get('archive_state')!='server_verified' or
        receipt.get('plan_sha256')!=plan['analysis']['selection']['parent_plan']):
        raise RuntimeError('verified source required')
    for k in ('questions.json','local-fields.json','protocol.json'):
        if file_sha(SOURCE/k)!=next(v['sha256'] for v in receipt['artifacts'] if v['name']==k):
            raise ValueError('parent artifact mismatch')
    if any('same_analysis_key' in m.get('reasons',()) and m.get('state') in ('completed','running') for m in pf.get('matches',())):
        raise RuntimeError('existing analysis must be reviewed before rerunning')
    folder=OUT/'local'
    if folder.exists():raise FileExistsError('inspect previous local run first')
    check_write(folder,256*2**20)
    rid='p4441-local-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','复用双部位原生输入，补充逐矩阵可行性上界及单坐标基线。',source)
    if record['id']!=rid or record['state']!='running':raise ValueError('registration failed')
    started=time.monotonic()
    def progress(i):
        now=time.monotonic()
        progress.last=now
        elapsed=now-started
        line=f'LP {i}/180 elapsed={elapsed:.1f}s ETA={elapsed*(180-i)/max(1,i):.1f}s'
        print(line,flush=True)
        with (folder/'output.log').open('a',encoding='utf8') as log:print(line,file=log,flush=True)
        check_write(folder,32*2**20)
    status='failed';conclusion={}
    try:
        folder.mkdir()
        save(folder/'registration.json',record)
        save(folder/'preflight.json',pf)
        save(folder/'protocol.json',plan)
        save(folder/'reproducibility.json',dict(source=source,manifest=receipt['manifest_sha256'],run_id=rid,
             identity=runtime_identity(),method='analysis_only',script=file_sha(CODE),solver=file_sha(SOLVER)))
        shutil.copyfile(SOURCE/'questions.json',folder/'questions.json')
        for path in (CODE,SOLVER):shutil.copyfile(path,folder/path.name)
        progress(0)
        conclusion=audit(folder,plan,progress)
        status='completed'
    except BaseException as err:
        if isinstance(err,(TimeoutError,KeyboardInterrupt)):status='interrupted'
        conclusion=dict(error=traceback.format_exc())
        raise
    finally:
        save(folder/'conclusion.json',conclusion)
        roles={'protocol.json':'protocol','questions.json':'questions','reproducibility.json':'reproducibility',
               CODE.name:'script',SOLVER.name:'script','case_results.jsonl.gz':'case_results','output.log':'log',
               'conclusion.json':'results','witnesses.npz':'derived'}
        manifest=folder/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core')
                          for k,v in roles.items() if (folder/k).is_file()]))
        rec=client.submit(rid,manifest,status,json.dumps(conclusion,ensure_ascii=False)[:7000])
        print(rid,rec['archive_state'],rec['readback_verified'])

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=('freeze','preflight','run'))
    cli.add_argument('--token-file',type=Path)
    args=cli.parse_args()
    check_write(OUT,256*2**20)
    plan=design()
    p=OUT/'analysis.plan.json'
    if p.exists():
        if read(p)!=plan:raise ValueError('frozen plan drift; version before running')
    elif args.action=='freeze':save(p,plan)
    else:raise ValueError('freeze plan first')
    print('plan',digest(plan))
    if args.action=='freeze':return
    client=Client(token_file=args.token_file)
    pf=client.preflight(plan)
    save(OUT/('check-'+str(time.time_ns())+'.json'),pf)
    print('preflight',pf['preflight_id'])
    if args.action=='run':execute(plan,client,pf)
if __name__=='__main__':main()
