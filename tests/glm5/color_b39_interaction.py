"""Prospective CPU-only comparison of two-factor versus one-factor B39 margin predictions."""
import argparse
from collections import defaultdict
import json
import shutil
import time

import numpy as np

from color_b39_boundary import OUT as MAIN, ENTRY as PARENT_ENTRY, ROOT, prior, read, save, digest, file_sha
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client
from shared.dist_protocol.test_archive import validate_plan

ENTRY=PARENT_ENTRY.with_name('color_b39_interaction.py')
OUT=MAIN/'factor-prediction'


def freeze(record):
    checked_dir(OUT,20*2**20,operation='B39 G/U 加和预测')
    plan=read(record/'protocol.json')
    registered=read(record/'review.json')
    protocol=plan|dict(title='B39 两项单独干预能否预测十六单元的联合写入',
        objective='给定只换 G 和只换 U 的实测分差，在两套新句式中预测二者共同替换的分差。',
        principle='用未改动状态和两次单独替换构成无拟合加和预测；与只换 G、只换 U、无变化比较。仅使用原档案。',
        hypothesis='两因素加和在配对临界状态可预测联合替换，比三种基线误差低。',
        criteria='主要对象是配对输入构造的 B39 临界点，天然与改读单列。每个独立句式至少12家族，两种颜色均出现；四种预测同题，按家族等权。加和的MSE比每个基线至少低2%，家族配对95%区间下界均大于0。记录最坏逐题误差和产物可用性。',
        alternatives='G 与 U 的乘积交互、BF16 舍入、下游归一化、状态插值特异。',
        analysis=dict(method_version='color-b39-factor-prediction.v1',selection=dict(source=registered['server_run_id'],
            source_plan=digest(plan),primary='paired',frames=['seal','ledger'],minimum_families=12,gain=.02,
            baselines=['gate','up','unchanged'],code=file_sha(ENTRY),ci_code=file_sha(PARENT_ENTRY.with_name('long_color_binding.py'))),
            scoring_sha256=digest(['G+U-base',.02,12,'all three baselines and both frames']),
            code_sha256=file_sha(ENTRY),required_artifact_roles=['questions','case_results','results']),
        entrypoint_sha256=file_sha(ENTRY),execution_args=['execute'])
    validate_plan(protocol)
    save(OUT/'plan.json',protocol)
    print(digest(protocol),flush=True)


def measure(path,run):
    data=[]
    for line in (path/'case_results.jsonl').read_bytes().splitlines():
        r=json.loads(line)
        predictions={}
        for mode,c in r['conditions'].items():
            g,u,y=[c['arms'][k]['m'] for k in ('gate16','up16','top16')]
            p=dict(add=g+u-c['base'],gate=g,up=u,unchanged=c['base'])
            predictions[mode]=dict(prediction=p,actual=y,errors={k:(v-y)**2 for k,v in p.items()})
        data.append(dict(case_id=r['case_id'],family_id=r['family_id'],frame=r['panel'],run_id=run,
                         target=r['expected'][0],missing=None if predictions else 'no eligible or calibrated intervention',
                         predictions=predictions))
    report={}
    for frame in ('seal','ledger'):
        report[frame]={}
        for mode in ('natural','routed','paired'):
            rows=[r for r in data if r['frame']==frame and mode in r['predictions']]
            groups=defaultdict(list)
            keys=('add','gate','up','unchanged')
            for row in rows:
                groups[row['family_id']].append([row['predictions'][mode]['errors'][k] for k in keys])
            panel=dict(n=len(rows),families=len(groups),passed=False)
            if groups:
                values=np.stack([np.mean(v,axis=0) for v in groups.values()])
                mse=values.mean(0)
                intervals={k:prior.ci(values[:,j]-values[:,0]) for j,k in enumerate(keys) if j}
                worst=max(rows,key=lambda r:r['predictions'][mode]['errors']['add'])
                panel.update(mse=dict(zip(keys,mse.tolist())),ci=intervals,counter=worst['case_id'],
                    passed=bool(len(groups)>=12 and len({r['target'] for r in rows})==2 and
                                all(mse[j]>0 and 1-mse[0]/mse[j]>=.02 and intervals[k][0]>0
                                    for j,k in enumerate(keys) if j)))
            report[frame][mode]=panel
    return dict(run_id=run,panels=report,passed=all(report[f]['paired']['passed'] for f in report)),data


def execute(record,token):
    plan=read(OUT/'plan.json')
    if file_sha(ENTRY)!=plan['entrypoint_sha256']:
        raise ValueError('frozen prediction changed')
    review=read(record/'review.json')
    path=ROOT/review['scratch']
    ack=read(path/'server-receipt.json')
    if (not ack['readback_verified'] or ack['archive_state']!='server_verified'
            or ack['run_id']!=plan['analysis']['selection']['source']
            or ack['plan_sha256']!=plan['analysis']['selection']['source_plan']):
        raise ValueError('verified source required')
    shas={i['name']:i['sha256'] for i in ack['artifacts']}
    for name in ('questions.jsonl','case_results.jsonl','conclusion.json'):
        if shas.get(name)!=file_sha(path/name):
            raise ValueError('source mismatch '+name)
    client=Client(token_file=token)
    pf=client.preflight(plan)
    save(OUT/'preflight.json',pf)
    if any(i['suggestion'] in ('reuse_results','already_running') for i in pf['matches']):
        raise ValueError('existing matching test')
    run='b39-factor-prediction-'+str(time.time_ns())
    reg=client.start(pf,run,'analysis_only','两次单因素干预能否预测整组联合替换，三基线同题配对，无新增前向。',ack['run_id'])
    if reg['id']!=run or reg['state']!='running':
        raise ValueError('wrong registration')
    dest=checked_dir(OUT/run,20*2**20,operation='B39 加和结果归档')
    save(dest/'registration.json',reg)
    result,data=measure(path,run)
    save(dest/'conclusion.json',result)
    prior.jsonl(dest/'case_results.jsonl',data)
    save(dest/'protocol.json',plan)
    shutil.copyfile(path/'questions.jsonl',dest/'questions.jsonl')
    shutil.copyfile(ENTRY,dest/'test.py')
    save(dest/'reproducibility.json',dict(source_receipt=ack['receipt_sha256'],original_sha=shas['case_results.jsonl'],
         ranking_code=file_sha(PARENT_ENTRY.with_name('long_color_binding.py')),cases=len(data),run_id=run))
    (dest/'output.log').write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
    roles={'test.py':'script','case_results.jsonl':'case_results','questions.jsonl':'questions','protocol.json':'protocol',
           'conclusion.json':'results','output.log':'log','reproducibility.json':'reproducibility'}
    save(dest/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in roles.items()]))
    state=dict(run_id=run,path=str(dest),result=result,archive_state='pending_upload')
    save(OUT/'closeout.json',state)
    proof=client.submit(run,dest/'archive-files.json','completed',json.dumps(result,ensure_ascii=False))
    save(OUT/'closeout.json',state|dict(archive_state=proof['archive_state'],receipt=proof['receipt_sha256']))
    print(run,proof['archive_state'],flush=True)


if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('freeze','execute'))
    p.add_argument('record',type=Path)
    p.add_argument('--token-file',type=Path)
    args=p.parse_args()
    if args.stage=='freeze':
        freeze(args.record)
    else:
        execute(args.record,args.token_file)
