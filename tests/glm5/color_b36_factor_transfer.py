"""Read-only gate/value follow-up on the verified B36 archive."""

import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np

from color_late_mlp_factors import ROOT, MAIN, axes, ci, jsonl, read, read_lines, separate
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, runtime_identity, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan

ENTRY = Path(__file__).resolve()
OUT = MAIN/'verified-b36-followup'
REVIEW = ROOT/'tests/glm5/result/routine/run-ob2p0gs1/review.json'
CONTRASTS = ('color_swap','query_swap')


def evidence():
    row=read(REVIEW)
    path=Path(row['scratch'])
    receipt=read(path/'server-receipt.json')
    if row['status']!='finished' or receipt['archive_state']!='server_verified' or not receipt['readback_verified']:
        raise ValueError('B36 source must have a verified archive')
    return path,receipt


def prepare():
    checked_dir(OUT,25*2**20,operation='B36 八单元门控／值复核')
    path,receipt=evidence()
    original=read(path/'protocol.json')
    code=file_sha(ENTRY)
    dependencies={'color_b36_factor_transfer.py':code,
                  'color_late_mlp_factors.py':file_sha(ENTRY.with_name('color_late_mlp_factors.py'))}
    rules=dict(source_run=receipt['run_id'],source_receipt=receipt['receipt_sha256'],fit='confirm',
               evaluation='heldout_frame',target='B36 eight previously frozen native units',rank=2,
               min_gain=.02,min_family_count=32,rounding_p95=.25,dependencies=dependencies)
    protocol=original|dict(title='B36 八单元的门控和值变化，跨句式同秩重建',
        objective='用已核验的 B36 原值区分门控和值变化，并检验两种贡献分开学习是否改善新句式的同秩重建。',
        principle='用现有 G/U/A 和对称乘积分解。仅用原句式拟合一个 G 与一个 U 方向，和同秩 SVD、原生坐标比较新句式。',
        hypothesis='分开的 G/U 方向可重建更多未见句式的已观测激活差。',
        alternatives='门控和值重叠或抵消、单纯低秩压缩、舍入、已观测激活重建不等于能预测输出。',
        criteria='每套至少 32 个独立家族，原生激活重算 P95 绝对误差≤0.25。两种基线等秩为二，新句式家族等权 MSE 改善均须≥2%，95% 配对区间下界大于零。单列反例和门控／值幅值。仅复用已归档数据，不增加模型前向。',
        analysis=dict(method_version='color-b36-factor-transfer.v1',code_sha256=digest(dependencies),
            scoring_sha256=digest(rules),selection=rules,required_artifact_roles=['questions','case_results','native_field']),
        entrypoint_sha256=code,execution_args=['execute'])
    validate_plan(protocol)
    save(OUT/'plan.json',protocol)
    print(json.dumps(dict(source=receipt['run_id'],plan_sha256=digest(protocol)),ensure_ascii=False),flush=True)


def measure(path,receipt,run):
    records={r['case_id']:r for r in read_lines(path/'case_results.jsonl')}
    proof={r['name']:r['sha256'] for r in receipt['artifacts']}
    panels={}
    for split in ('confirm','heldout_frame'):
        cases, clean, routed = [],[],[]
        for contrast in CONTRASTS:
            key=f'{split}-{contrast}'
            name=key+'-field.npz'
            if file_sha(path/name)!=proof[name]:
                raise ValueError('source native artifact changed')
            with np.load(path/name,allow_pickle=False) as shard:
                ids=shard['case_ids'].tolist()
                assert all(records[c][key]['row']==i for i,c in enumerate(ids))
                cases.extend(ids)
                clean.append(shard['B36_clean'])
                routed.append(shard['B36_route'])
        y,g,u,reconstruction=separate(np.vstack(clean),np.vstack(routed))
        groups={r['family_id'] for r in (records[id] for id in cases)}
        if len(groups)<32 or y.shape!=(len(cases),8):
            raise ValueError('frozen family count or receiver width differs')
        panels[split]=dict(cases=cases,groups=sorted(groups),y=y,g=g,u=u,err=float(np.quantile(abs(y-reconstruction),.95)))
    train,test=panels['confirm'],panels['heldout_frame']
    if set(train['groups'])&set(test['groups']):
        raise ValueError('training groups overlap held-out groups')
    weights=dict(g_u=np.linalg.qr(np.column_stack((axes(train['g'],1),axes(train['u'],1))))[0][:,:2],
        svd=axes(train['y'],2),coordinates=np.eye(8)[:,np.argsort(-train['y'].var(0),kind='stable')[:2]])
    center=train['y'].mean(0)
    target=test['y']-center
    losses={name:((target-(target@basis)@basis.T)**2).mean(1) for name,basis in weights.items()}
    pair_scores={name:np.array([values[[records[c]['family_id']==grp for c in test['cases']]].mean() for grp in test['groups']])
                 for name,values in losses.items()}
    mse={name:float(values.mean()) for name,values in pair_scores.items()}
    gain={name:1-mse['g_u']/max(mse[name],1e-12) for name in ('svd','coordinates')}
    interval={name:ci(pair_scores[name]-pair_scores['g_u']) for name in gain}
    observed=[]
    stats={}
    for name,panel in panels.items():
        n_g,n_u=np.linalg.norm(panel['g'],axis=1),np.linalg.norm(panel['u'],axis=1)
        gate_share=n_g/np.maximum(n_g+n_u,1e-9)
        stats[name]=dict(cases=len(panel['cases']),families=len(panel['groups']),rounding_error_p95=panel['err'],
                         median_gate_share=float(np.median(gate_share)))
        for i,case in enumerate(panel['cases']):
            observed.append(dict(case_id=case,run_id=run,source_run_id=receipt['run_id'],split=name,
               delta_a=panel['y'][i].tolist(),delta_gate=panel['g'][i].tolist(),delta_up=panel['u'][i].tolist(),
               expected=records[case]['expected'],
               mse={k:float(v[i]) for k,v in losses.items()} if name=='heldout_frame' else {}))
    worst=max((r for r in observed if r['mse']),key=lambda r:r['mse']['g_u']-r['mse']['svd'])
    passed=max(v['err'] for v in panels.values())<=.25 and min(gain.values())>=.02 and min(v[0] for v in interval.values())>0
    return dict(run_id=run,source_run=receipt['run_id'],scope='observed activation reconstruction',units=read(path/'protocol.json')['analysis']['selection']['candidate'],
                panels=stats,mse=mse,gain=gain,ci95=interval,passed=passed,counterexample=worst),observed,weights,center


def execute(token_file):
    path,receipt=evidence()
    protocol=read(OUT/'plan.json')
    rules=protocol['analysis']['selection']
    if rules['source_receipt']!=receipt['receipt_sha256'] or protocol['entrypoint_sha256']!=file_sha(ENTRY):
        raise ValueError('frozen source or analysis code differs')
    for name,sha in rules['dependencies'].items():
        if file_sha(ENTRY.with_name(name))!=sha:
            raise ValueError('analysis dependency changed')
    verified={item['name']:item['sha256'] for item in receipt['artifacts']}
    for name in ('protocol.json','questions.jsonl','case_results.jsonl'):
        if verified.get(name)!=file_sha(path/name):
            raise ValueError(f'source metadata changed: {name}')
    client=Client(token_file=token_file)
    pf=client.preflight(protocol)
    save(OUT/'preflight.json',pf)
    if any(row['suggestion'] in ('reuse_results','already_running') for row in pf['matches']):
        raise ValueError('exact analysis already exists; inspect the preflight matches')
    run=f'b36-factor-transfer-{time.time_ns()}'
    result=client.start(pf,run,'analysis_only','B38 原场受中心容量门阻塞，先复用已审计技术归档的 B36 八单元，独立回答 G/U 分解和同秩重建问题。',receipt['run_id'])
    if result['id']!=run or result['state']!='running':
        raise ValueError('analysis registration is not current')
    out=checked_dir(OUT/run,20*2**20,operation='B36 CPU 结果归档')
    save(out/'registration.json',result)
    shutil.copyfile(ENTRY,out/'test.py')
    shutil.copyfile(path/'questions.jsonl',out/'questions.jsonl')
    save(out/'protocol.json',protocol)
    save(out/'reproducibility.json',dict(runtime=runtime_identity(),run_id=run,source_receipt=receipt['receipt_sha256']))
    summary,rows,weights,center=measure(path,receipt,run)
    save(out/'conclusion.json',summary)
    jsonl(out/'case_results.jsonl',rows)
    save(out/'directions.json',dict(components={k:v.tolist() for k,v in weights.items()},mean=center.tolist()))
    (out/'output.log').write_text(json.dumps(summary,ensure_ascii=False)+'\n',encoding='utf8')
    role={'test.py':'script','questions.jsonl':'questions','protocol.json':'protocol','reproducibility.json':'reproducibility',
          'conclusion.json':'results','case_results.jsonl':'case_results','output.log':'log','directions.json':'derived'}
    file=out/'archive-files.json'
    save(file,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='important' if v=='derived' else 'core')
                                                         for k,v in role.items()]))
    state=dict(run_id=run,path=str(out),summary=summary)
    try:
        ack=client.submit(run,file,'completed',json.dumps(summary,ensure_ascii=False))
        state.update(archive_state=ack['archive_state'],receipt=ack['receipt_sha256'])
    except (RuntimeError,OSError,ValueError) as issue:
        state.update(archive_state='pending_upload',archive_error=str(issue))
    save(OUT/'closeout.json',state)
    print(json.dumps({k:state[k] for k in ('run_id','archive_state')}|dict(mse=summary['mse'],panels=summary['panels']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=('prepare','execute'))
    parser.add_argument('--token-file',type=Path)
    args=parser.parse_args()
    if args.step=='prepare':
        prepare()
    else:
        execute(args.token_file)
