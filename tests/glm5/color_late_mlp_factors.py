"""Registered read-only follow-up: separate G/U response and test low-rank reuse."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir, check_write
from deploy.test_archive_client import Client, runtime_identity, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan
from long_color_binding import ci, jsonl

ENTRY=Path(__file__).resolve()
MAIN=ROOT/'tests/glm5/result/color_late_mlp_14b_v1'
OUT=MAIN/'gate-value-followup'
RANK=4


def read(path):
    return json.loads(path.read_bytes())


def prepare(parent_review):
    checked_dir(OUT,24*2**20,operation='MLP 门控和值分解')
    parent=read(MAIN/'plan.json')
    run=read(parent_review)['server_run_id']
    code=file_sha(ENTRY)
    rules=dict(source_run=run,fit='confirm',evaluation='new_frame',units='same primary frozen candidate',
        rank=RANK,min_family_count=24,min_gain=.02,rounding_p95_max=.25,
        rank_split='two gate directions and two value directions, QR union',
        baseline='rank-four SVD of total delta A and rank-four highest variance coordinate baseline',
        scope='reconstruction from observed delta A, no new model forward, not a parameter decomposition')
    plan=parent|dict(title='冻结 MLP 单元的门控／值投影分解和跨句式低秩复用',
        objective='区分 B32 后候选 MLP 单元的门控与值变化，并检验这 16 个单元的响应能否用低维结构重建。',
        principle='用中点分解把激活变化拆成 G 与 U 两项。只在原句式拟合低秩方向，冻结后在新句式重建已观测激活差。',
        hypothesis='按 G/U 分开学习的同秩空间能优于普通 SVD 和相同预算原生坐标，对新句式保持重建增益。',
        alternatives='浮点舍入、低秩重建仅解释激活而不解释选词、词面和结构混杂、G/U 的相关与抵消。',
        criteria='只用父档案的 16 个冻结原生单元和真实 G/U/A。每套材料至少 24 个独立家族，逐元素激活重算绝对误差 P95≤0.25。四维 G/U 子空间在新句式相对两种同预算基线均须降低 MSE 2%，家族配对 95% 区间下界大于零。门控／值的大小及方向条件单列。含已观测状态的重建不可作为在线预测或 VPD 权重分解。',
        analysis=dict(method_version='color-late-mlp-gate-value.v1',code_sha256=code,scoring_sha256=digest(rules),
          selection=rules,required_artifact_roles=['questions','case_results','native_field']),
        entrypoint_sha256=code,execution_args=['execute'])
    validate_plan(plan)
    save(OUT/'plan.json',plan)
    print(json.dumps(dict(plan_sha256=digest(plan),source=run),ensure_ascii=False),flush=True)


def bf16(x):
    words=np.asarray(x,dtype=np.float32).view(np.uint32)
    rounded=words+np.uint32(0x7fff)+((words>>16)&1)
    return (rounded&np.uint32(0xffff0000)).view(np.float32)


def separate(a,b):
    gu=[(bf16(x[:,0]/(1+np.exp(-np.clip(x[:,0],-80,80)))),x[:,1]) for x in (a,b)]
    (g0,u0),(g1,u1)=gu
    gate=(g1-g0)*(u0+u1)*.5
    up=(u1-u0)*(g0+g1)*.5
    expected=bf16(g1*u1)-bf16(g0*u0)
    measured=b[:,2]-a[:,2]
    return measured,gate,up,expected


def rows_by_shard(path,receipt,panel,records):
    name=f'{panel}-field.npz'
    item=next((entry for entry in receipt['artifacts'] if entry['name']==name),None)
    if item is None or item['sha256']!=file_sha(path/name):
        raise ValueError(f'{panel} has no verified source field')
    with np.load(path/name,allow_pickle=False) as field:
        cases=field['case_ids'].tolist()
        a,b=field['unit_clean'],field['unit_route']
    if a.shape!=b.shape or a.shape!=(len(cases),3,16) or any(records[key][panel]['row']!=i for i,key in enumerate(cases)):
        raise ValueError('same-case field axes mismatch')
    families=sorted({records[key]['family_id'] for key in cases})
    if len(families)<24:
        raise ValueError('not enough independent families')
    y,g,u,reconstruction=separate(a,b)
    error=np.abs(y-reconstruction)
    return dict(cases=cases,families=families,y=y,g=g,u=u,error=error)


def axes(matrix,rank):
    return np.linalg.svd(matrix-matrix.mean(0),full_matrices=False)[2][:rank].T


def analyze(path,receipt,run):
    report=read(path/'conclusion.json')
    rows=read_lines(path/'case_results.jsonl')
    records={r['case_id']:r for r in rows}
    if any(not report['numerical'].get(k,{}).get('passed') or not report['behavior'].get(k,{}).get('passed')
           for k in ('confirm','new_frame')):
        raise ValueError('source behavior or native replay gate unavailable')
    train,test=(rows_by_shard(path,receipt,panel,records) for panel in ('confirm','new_frame'))
    if set(train['families'])&set(test['families']):
        raise ValueError('fit and heldout families overlap')
    center=train['y'].mean(0)
    combined=np.column_stack((axes(train['g'],2),axes(train['u'],2)))
    shared=np.linalg.qr(combined)[0][:,:RANK]
    svd=axes(train['y'],RANK)
    coordinate=np.eye(train['y'].shape[1])[:,np.argsort(-train['y'].var(0),kind='stable')[:RANK]]
    weights={name:basis for name,basis in [('svd',svd),('g_u',shared),('coordinates',coordinate)]}
    target=test['y']-center
    errors={name:np.mean((target-(target@basis)@basis.T)**2,axis=1) for name,basis in weights.items()}
    grouped={name:np.array([np.mean([values[i] for i,k in enumerate(test['cases']) if records[k]['family_id']==f])
                           for f in test['families']]) for name,values in errors.items()}
    mse={name:float(v.mean()) for name,v in grouped.items()}
    gains={name:1-mse['g_u']/max(mse[name],1e-12) for name in ('svd','coordinates')}
    intervals={name:ci(grouped[name]-grouped['g_u']) for name in ('svd','coordinates')}
    numeric={key:float(np.quantile(panel['error'],.95)) for key,panel in [('confirm',train),('new_frame',test)]}
    passed=max(numeric.values())<=.25 and min(gains.values())>=.02 and min(v[0] for v in intervals.values())>0
    summaries={}
    observed=[]
    for name,panel in [('confirm',train),('new_frame',test)]:
        ng,nu=np.linalg.norm(panel['g'],axis=1),np.linalg.norm(panel['u'],axis=1)
        frac=ng/np.maximum(ng+nu,1e-8)
        summaries[name]=dict(n=len(panel['cases']),families=len(panel['families']),
            median_gate_fraction=float(np.median(frac)),
            median_gate_l2=float(np.median(ng)),median_up_l2=float(np.median(nu)))
        for i,case in enumerate(panel['cases']):
            observed.append(dict(case_id=case,run_id=run,source_run_id=receipt['run_id'],split=name,
                expected=records[case]['expected'],gate=panel['g'][i].tolist(),up=panel['u'][i].tolist(),
                actual_delta=panel['y'][i].tolist(),gate_fraction=float(frac[i]),
                errors={k:float(v[i]) for k,v in errors.items()} if name=='new_frame' else {}))
    worst=max((r for r in observed if r['errors']),key=lambda r:r['errors']['g_u']-r['errors']['svd'])
    return dict(run_id=run,source_run=receipt['run_id'],block=report['candidate']['mlp'],units=report['candidate']['units'],
        scope='observed activation reconstruction',passed=passed,mse=mse,gains=gains,ci95=intervals,
        bf16_reconstruction_error_p95=numeric,amplitude=summaries,counterexample=worst),observed,weights


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def execute(parent_review,token_file):
    plan=read(OUT/'plan.json')
    source=read(parent_review)
    if source['archive_state']!='server_verified' or source['status']!='finished':
        raise ValueError('parent archive has not been verified')
    path=Path(source['scratch'])
    receipt=read(path/'server-receipt.json')
    if not receipt['readback_verified'] or plan['analysis']['selection']['source_run']!=receipt['run_id']:
        raise ValueError('parent receipt mismatches the frozen plan')
    if file_sha(ENTRY)!=plan['entrypoint_sha256']:
        raise ValueError('frozen analysis script changed')
    questions=path/'questions.jsonl'
    if file_sha(questions)!=plan['dataset']['questions_file_sha256']:
        raise ValueError('parent question file hash differs')
    client=Client(token_file=token_file)
    preflight=client.preflight(plan)
    save(OUT/'preflight.json',preflight)
    run=f'late-mlp-factor-{time.time_ns()}'
    registration=client.start(preflight,run,'analysis_only','只复用已归档的 G/U/A 原值，冻结跨句式同秩重建和门控／值贡献比较。',receipt['run_id'])
    if registration['id']!=run or registration['state']!='running':
        raise ValueError('unexpected archive registration')
    work=checked_dir(OUT/run,24*2**20,operation='归档 MLP 门控和值验证')
    save(work/'registration.json',registration)
    shutil.copyfile(ENTRY,work/'test.py')
    shutil.copyfile(questions,work/'questions.jsonl')
    save(work/'protocol.json',plan)
    save(work/'reproducibility.json',dict(run_id=run,source_receipt=receipt['receipt_sha256'],runtime=runtime_identity()))
    summary,rows,weights=analyze(path,receipt,run)
    save(work/'conclusion.json',summary)
    jsonl(work/'case_results.jsonl',rows)
    save(work/'directions.json',{key:value.tolist() for key,value in weights.items()})
    check_write(work,65536,operation='保存 G/U 复核日志')
    (work/'output.log').write_text(json.dumps(summary,ensure_ascii=False)+'\n',encoding='utf8')
    roles={'test.py':'script','questions.jsonl':'questions','protocol.json':'protocol','reproducibility.json':'reproducibility',
           'conclusion.json':'results','case_results.jsonl':'case_results','output.log':'log','directions.json':'derived'}
    manifest=work/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[
        dict(path=name,role=role,retention='important' if role=='derived' else 'core') for name,role in roles.items()]))
    verified=client.submit(run,manifest,'completed',json.dumps(summary,ensure_ascii=False))
    save(OUT/'closeout.json',dict(run_id=run,path=str(work),evidence=verified['evidence_status'],
                                archive_state=verified['archive_state'],receipt=verified['receipt_sha256'],summary=summary))
    print(json.dumps(dict(run_id=run,archive_state=verified['archive_state'],passed=summary['passed'],
                          mse=summary['mse'],amplitude=summary['amplitude']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','execute'))
    parser.add_argument('--parent-review',required=True,type=Path)
    parser.add_argument('--token-file',type=Path)
    args=parser.parse_args()
    if args.command=='prepare':
        prepare(args.parent_review)
    else:
        execute(args.parent_review,args.token_file)
