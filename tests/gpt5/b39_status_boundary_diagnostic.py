"""Analyze paired archived Qwen3-14B responses, with no model execution."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import b39_status_margin_forecast as prior
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import canonical, digest, file_sha, validate_plan


RUN = 'q14-u16269-status-boundary-failure-v1'
OUT = prior.OUT.parent/'status_boundary_failure_v1'
NEW = prior.SOURCE.parent/'run-sysdtld3'
PARENT = 'routine-run-sysdtld3-1796035309439027900'
RECEIPT = '495c7b32b05a9903e2d6eb6f65264ed474ee077f7336f1638316eabea6541f8d'
PARENTS = ((prior.SOURCE, prior.PARENT, prior.PARENT_SHA), (NEW, PARENT, RECEIPT))
SEED = 1626931
METHOD = 'status-boundary-failure-v1'
STAGES = ('correct', 'backup_at_or_below_current', 'third_colour_at_or_above_backup',
          'first_other_colour', 'first_outside_colour_aliases', 'completion_after_backup_alias')


def plan():
    design = prior.read(NEW/'protocol.json')
    design.pop('execution_binding', None)
    script = file_sha(Path(__file__))
    selection = dict(parents={run:sha for _,run,sha in PARENTS}, exposure='all four frames previously opened',
                     fit=['S1','S2'], evaluate=['S3','S4'], unit='B39/U16269', seed=SEED,
                     bootstrap_family_draws=4000, alpha=1., stages=STAGES,
                     predictor='paired relational prefix features of invalid row plus training-standardized measured delta A',
                     negative_control='swap both role-pairs with the other family within frame, role order, blue key and position; score with identical fitted coefficients',
                     helper_sha256=file_sha(Path(prior.__file__)))
    design.update(title='状态改变后，备选分数到自然换答的失败位置与单元增量',
                  objective='对两个既有面板逐对定位失效题首个可观测失败边界，估计单元对分差变化的样本外附加信息。',
                  principle='测量的目标为失效减生效的备选相对现行支持；S1/S2 拟合，分别评价 S3 和 S4，配对家族抽样。',
                  hypothesis='自然单元变化在两种已开封新正文上均提供可重复的附加信息。',
                  alternatives='位置与角色解释、单元只是共变、现行分数领先、第三色胜出或回答格式失败。',
                  criteria='S3、S4 分别要求 MAE 比前缀关系基线降低至少 10%，配对家族自助 95% 区间下界大于零，并优于交换单元的同参数对照。诊断为回顾性。',
                  entrypoint_sha256=script, execution_args=['run'])
    design['analysis'] = dict(method_version=METHOD,code_sha256=script,scoring_sha256=script,selection=selection,
        required_artifact_roles=['protocol','questions','case_results','results','script','log','reproducibility'])
    validate_plan(design)
    return design


def verify_inputs():
    check = prior.read(OUT/'center-check.json')
    for directory,run,sha in PARENTS:
        signed = check['parents'][run]
        assert signed['receipt_sha256']==sha and signed['readback_verified']
        names = ['case_results.jsonl','questions.jsonl','protocol.json']
        if directory==prior.SOURCE:
            names.append('freeze.json')
        assert all(file_sha(directory/name)==signed['artifacts'][name] for name in names)
    acq = [prior.read(directory/'protocol.json')['acquisition'] for directory,_,_ in PARENTS]
    for k in ('model_snapshot','tokenizer_sha256','precision'):
        assert acq[0][k]==acq[1][k]


def pairs(directory, aliases):
    questions = {r['case_id']:r for r in prior.lines(directory/'questions.jsonl')}
    cases = prior.lines(directory/'case_results.jsonl')
    assert len(questions)==len({r['case_id'] for r in cases})==len(cases)==384
    groups = defaultdict(dict)
    for r in cases:
        q = questions[r['case_id']]
        assert all(q[k]==r[k] for k in ('input_sha256','family','frame','blue_role','status','gold','role_order','blue_id','blue_position'))
        assert hashlib.sha256(canonical(q['input_ids'])+b'\n').hexdigest()==q['input_sha256']
        groups[r['family'],r['blue_role']][r['status']] = r
    assert len(groups)==192
    output, features = [], []
    for key, group in sorted(groups.items()):
        on,off = group['生效'],group['失效']
        qon,qoff = questions[on['case_id']],questions[off['case_id']]
        assert len(qon['input_ids'])==len(qoff['input_ids'])
        assert [i for i,(a,b) in enumerate(zip(qon['input_ids'],qoff['input_ids'])) if a!=b]==[qoff['state_slot']]
        feats, k = prior.prefix(qoff)
        back = prior.COLORS[k]
        assert off['gold']==back and on['gold']=='绿'
        scores = off['color_scores']
        margin_on,margin_off = [r['color_scores'][back]-r['color_scores']['绿'] for r in (on,off)]
        third, = set(prior.COLORS)-{back,'绿'}
        first = next((colour for colour,ids in aliases.items() if off['first_token'] in ids),None)
        assert not off['tokens'] or off['tokens'][0]==off['first_token']
        correct = off['ended'] and off['answer'].strip() in (back,back+'色')
        assert correct==off['correct']
        if correct:
            stage = STAGES[0]
        elif margin_off<=0:
            stage = STAGES[1]
        elif scores[third]>=scores[back]:
            stage = STAGES[2]
        elif first!=back:
            stage = STAGES[3] if first else STAGES[4]
        else:
            stage = STAGES[5]
        row = {k:off[k] for k in ('case_id','family','frame','role_order','blue_id','blue_position','blue_role',
                                  'input_sha256','answer','ended','correct','first_token')}
        row.update(on_case_id=on['case_id'],on_input_sha256=on['input_sha256'],backup=back,
                   first_alias=first, stage=stage, margin_on=margin_on, margin_off=margin_off,
                   delta_margin=margin_off-margin_on, delta_A=off['A']-on['A'], third_minus_backup=scores[third]-scores[back])
        output.append(row)
        features.append(feats['relational'])
    return output, features


def analyze():
    aliases = prior.read(prior.SOURCE/'freeze.json')['answers']
    panels = [pairs(directory,aliases) for directory,_,_ in PARENTS]
    rows, features = [panels[0][i]+panels[1][i] for i in (0,1)]
    train = np.arange(len(panels[0][0]))
    test = np.arange(len(train),len(rows))
    y = np.array([r['delta_margin'] for r in rows])
    a = np.array([r['delta_A'] for r in rows])
    z = (a-a[train].mean())/a[train].std()
    full = [dict(f,measured_delta=float(v)) for f,v in zip(features,z,strict=True)]
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[tuple(r[k] for k in ('frame','role_order','blue_id','blue_position','blue_role'))].append(i)
    assert all(len(indices)==2 for indices in groups.values())
    swapped = list(full)
    for i,j in groups.values():
        assert rows[i]['family']!=rows[j]['family']
        swapped[i],swapped[j] = dict(features[i],measured_delta=float(z[j])),dict(features[j],measured_delta=float(z[i]))
        rows[i]['control_donor_family'],rows[j]['control_donor_family'] = rows[j]['family'],rows[i]['family']
    # Only test inputs are swapped. Coefficients and target values remain identical.
    control_input = full[:len(train)]+swapped[len(train):]
    for label,matrix in [('prefix',features),('prefix_and_unit',full),('swapped_unit',control_input)]:
        for i,value in zip(test,prior.predict(matrix,train,test,y),strict=True):
            rows[i].setdefault('estimates',{})[label]=float(value)
    summary = {}
    for frame in ('S1','S2','S3','S4'):
        subset = [r for r in rows if r['frame']==frame]
        by_family = defaultdict(list)
        for r in subset:
            by_family[r['family']].append(r)
        assert len(subset)==96 and len(by_family)==48 and all(len(v)==2 for v in by_family.values())
        counts = Counter(r['stage'] for r in subset)
        result = dict(pairs=len(subset),families=len(by_family),stages={s:counts[s] for s in STAGES},
                      increased=sum(r['delta_margin']>0 for r in subset),
                      initially_nonpositive=sum(r['margin_on']<=0 for r in subset),
                      crossed_from_nonpositive=sum(r['margin_on']<=0<r['margin_off'] for r in subset),
                      backup_above_current=sum(r['margin_off']>0 for r in subset),
                      first_outside_palette=sum(r['first_alias'] is None for r in subset),
                      incomplete=sum(not r['ended'] for r in subset),
                      median_current_lead=float(np.median([-r['margin_on'] for r in subset])),
                      median_delta_margin=float(np.median([r['delta_margin'] for r in subset])),
                      examples={stage:next((r['case_id'] for r in subset if r['stage']==stage),None) for stage in STAGES})
        if frame in ('S3','S4'):
            names = ('prefix','prefix_and_unit','swapped_unit')
            errors = np.array([[np.mean([abs(r['delta_margin']-r['estimates'][m]) for r in pair]) for m in names]
                              for _,pair in sorted(by_family.items())])
            base,native,control = errors.mean(axis=0)
            gain = errors[:,0]-errors[:,1]
            indices = np.random.default_rng(SEED).integers(0,len(gain),(4000,len(gain)))
            interval = np.quantile(gain[indices].mean(axis=1),[.025,.975])
            result.update(mae=dict(zip(names,errors.mean(axis=0).tolist())),relative_gain=float(1-native/base),
                          paired_gain_ci95=interval.tolist(),passed=bool(native<=.9*base and interval[0]>0 and native<control))
        summary[frame] = result
    return rows[len(train):], dict(frames=summary,passed=all(summary[f]['passed'] for f in ('S3','S4')),
        fit_pairs=len(train),evaluated_pairs=len(test),analysis_only=True,full_vocabulary_available=False,
        interpretation='Measured unit is a diagnostic covariate. All panels previously opened. No intervention.')


def execute(token, replay):
    checked_dir(OUT,30*2**20,operation='已归档状态对的 CPU 诊断')
    verify_inputs()
    design = plan()
    if replay:
        assert digest(design)==digest(prior.read(OUT/'protocol.json'))
        rows,result = analyze()
        assert rows==prior.lines(OUT/'case_results.jsonl') and result==prior.read(OUT/'conclusion.json')
        print('exact CPU replay',len(rows),'evaluated pairs')
        return
    client = Client(token_file=token)
    if (OUT/'server-receipt.json').exists():
        r = client.request('/runs/'+RUN+'/receipt?verify=true')
        assert r['readback_verified'] and r['receipt_sha256']==prior.read(OUT/'server-receipt.json')['receipt_sha256']
        print('existing receipt',r['receipt_sha256'])
        return
    pre = prior.read(OUT/'preflight.json') if (OUT/'preflight.json').exists() else client.preflight(design)
    assert pre['plan_sha256']==digest(design)
    save(OUT/'preflight.json',pre)
    if (OUT/'registration.json').exists():
        reg = prior.read(OUT/'registration.json')
    else:
        assert not any('same_analysis_key' in m['reasons'] for m in pre['matches'])
        reg = client.start(pre,RUN,'analysis_only','复用原档；新增首个失败边界和角色配平的自然单元交换对照。',PARENT)
        save(OUT/'registration.json',reg)
    assert reg['id']==RUN and reg['plan_sha']==digest(design)
    save(OUT/'protocol.json',design)
    shutil.copyfile(NEW/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(Path(__file__),OUT/'analysis.py')
    shutil.copyfile(Path(prior.__file__),OUT/'b39_status_margin_forecast.py')
    save(OUT/'reproducibility.json',dict(python=sys.version,numpy=np.__version__,platform=sys.platform,
        git_revision=prior.git_value('rev-parse','HEAD'),selection=design['analysis']['selection'],
        source_folders=[str(d.relative_to(prior.ROOT)) for d,_,_ in PARENTS],model=design['acquisition']['model_snapshot']))
    (OUT/'case_results.jsonl').touch()
    try:
        rows,result = analyze()
        (OUT/'case_results.jsonl').write_bytes(b''.join(canonical(r)+b'\n' for r in rows))
        status = 'completed'
    except (Exception,KeyboardInterrupt) as exc:
        status = 'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed'
        result = dict(error=type(exc).__name__+' '+str(exc))
    save(OUT/'conclusion.json',result)
    (OUT/'worker.log').write_text(f'CPU archive-pair analysis {status}: {RUN}\n'+str(result.get('error','')),encoding='utf-8')
    roles = {'analysis.py':'script','b39_status_margin_forecast.py':'script','questions.jsonl':'questions',
             'case_results.jsonl':'case_results','worker.log':'log','conclusion.json':'results','protocol.json':'protocol',
             'reproducibility.json':'reproducibility','center-check.json':'reproducibility'}
    save(OUT/'artifacts.json',dict(schema='research_test_files.v1',files=[
        dict(path=n,role=role,retention='core') for n,role in roles.items()]))
    receipt = client.submit(RUN,OUT/'artifacts.json',status,json.dumps({'status':status,'passed':result.get('passed'),'error':result.get('error')}))
    assert receipt['readback_verified'] and not receipt['missing_core_roles']
    if status!='completed':
        raise RuntimeError(result['error'])
    print('completed',receipt['receipt_sha256'],result['frames']['S3'],result['frames']['S4'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('run','replay','check'))
    parser.add_argument('--token-file',type=Path)
    args = parser.parse_args()
    if args.action=='check':
        verify_inputs()
        print('verified parent hashes and plan',digest(plan()))
    else:
        execute(args.token_file,args.action=='replay')
