"""Freeze a private out-of-sample prediction panel, or measure it through the routine runner."""
import argparse
from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
import random
import shutil
import sys
from unittest.mock import patch

import numpy as np
import b39_status_margin_forecast as prior
import b39_status_gate as native
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, runtime_identity, save
from shared.dist_protocol.test_archive import canonical, digest, file_sha, validate_plan


OUT = prior.OUT.parent/'status_margin_prospective_v1'
PREP = 'q14-u16269-prefix-independent-panel-preparation-v1'
SEED = 1626914
FRAMES = {'S3':('{obj}正在办理交接。','本页「{key}」登记「{color}」。'),
          'S4':('以下是{obj}的核对单。','本表「{key}」标记「{color}」。')}
PREFIXES = '泉湾 澄川 远浦 江桥 石港 竹汀 山溪 松岸 星垣 海亭 云渡 秋塘'.split()
OBJECTS = '计件夹 交接册 装运单 测量板 轮班牌 核对簿 备品柜 流转箱'.split()
RULE = ('新材料两种格式分别检验。实际绿色及非绿色每类至少12题，否则未决。'
        '备选减绿 MAE 相对最强基线下降至少10%，家族配对自助95%区间下界大于0，'
        '切换平衡准确率比最强基线高至少0.05。逐题完整颜色命中和冻结的原行为门另报。')


def put_lines(path,rows):
    native.panel.atomic(path,b''.join(canonical(r)+b'\n' for r in rows))


def identities():
    files = [Path(__file__).resolve(),Path(prior.__file__),Path(native.__file__),*native.sources()]
    return {str(f.relative_to(prior.ROOT)):file_sha(f) for f in files}


def material():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(native.panel.MODEL,local_files_only=True,use_fast=True)
    marker = prior.read(prior.SOURCE/'freeze.json')
    assert marker['tokenizer_sha256']==file_sha(native.panel.MODEL/'tokenizer.json')
    roster = list(product(PREFIXES,OBJECTS))
    conditions = list(product(FRAMES,native.ORDERINGS,'甲乙',('first','last')))*2
    random.Random(SEED).shuffle(conditions)
    rows = []
    with patch.dict(native.FRAMES,FRAMES,clear=True):
        for i,((prefix,noun),assignment) in enumerate(zip(roster,conditions,strict=True)):
            family = [native.case(tok,marker['answers'],f'pf{i:03}',prefix,prefix+noun,assignment,cell) for cell in native.CELLS]
            native.verify_family(family)
            rows+=family
    assert set(Counter(conditions).values())=={2}
    return rows


def check_parent(client):
    source = client.request('/runs/'+prior.PARENT+'/receipt?verify=true')
    assert source['readback_verified'] and source['receipt_sha256']==prior.PARENT_SHA
    hashes = {a['name']:a['sha256'] for a in source['artifacts']}
    for n in ('questions.jsonl','case_results.jsonl','protocol.json','freeze.json'):
        assert file_sha(prior.SOURCE/n)==hashes[n]
    r = client.request('/runs/'+prior.RUN+'/receipt?verify=true')
    assert r['readback_verified'] and r['receipt_sha256']==prior.read(prior.OUT/'server-receipt.json')['receipt_sha256']
    assert next(a['sha256'] for a in r['artifacts'] if a['name']=='analysis.py')==file_sha(Path(prior.__file__))
    assert next(a['sha256'] for a in r['artifacts'] if a['name']=='conclusion.json')==file_sha(prior.OUT/'conclusion.json')
    assert prior.read(prior.OUT/'conclusion.json')['passed']
    return r['receipt_sha256']


def forecasts(new):
    train = prior.lines(prior.SOURCE/'questions.jsonl')
    old = {r['case_id']:r for r in prior.lines(prior.SOURCE/'case_results.jsonl')}
    assert len(train)==len(old)==384
    assert {q['obj'] for q in train}.isdisjoint(q['obj'] for q in new)
    assert {q['input_sha256'] for q in train}.isdisjoint(q['input_sha256'] for q in new)
    y = []
    for q in train:
        r = old[q['case_id']]
        assert q['input_sha256']==r['input_sha256']
        scores = r['color_scores']
        y.append([scores[c]-scores['绿'] for c in prior.COLORS[1:]]+[r[k] for k in prior.TARGETS[2:]])
    features,backs = zip(*(prior.prefix(q) for q in train+new))
    pred = {}
    for method in prior.METHODS:
        pred[method] = prior.predict([f[method] for f in features],list(range(len(train))),
            list(range(len(train),len(features))),np.asarray(y))
    return [dict(case_id=q['case_id'],input_sha256=q['input_sha256'],family=q['family'],frame=q['frame'],
        backup=prior.COLORS[backs[i+len(train)]],forecast={m:p[i].tolist() for m,p in pred.items()}) for i,q in enumerate(new)]


def score_frame(rows, pred):
    families = sorted({r['family'] for r in rows})
    assert len(families)==48 and all(v==4 for v in Counter(r['family'] for r in rows).values())
    obs = np.array([r['answer'].strip().removesuffix('色') if r['ended'] else '' for r in rows])
    valid = np.isin(obs,prior.COLORS)
    switch = obs!='绿'
    counts = [int((valid & (switch==s)).sum()) for s in (False,True)]
    targets,backs = [],[]
    for r in rows:
        p = pred[r['case_id']]
        assert p['input_sha256']==r['input_sha256']
        backs.append(prior.COLORS.index(p['backup'])-1)
        s = r['color_scores']
        targets.append([s[c]-s['绿'] for c in prior.COLORS[1:]]+[r[k] for k in prior.TARGETS[2:]])
    y = np.array(targets)
    idx = np.arange(len(y))
    scores,errors = {},{}
    for method in prior.METHODS:
        p = np.array([pred[r['case_id']]['forecast'][method] for r in rows])
        cls = np.array(prior.COLORS)[np.c_[np.zeros(len(y)),p[:,:2]].argmax(1)]
        err = np.abs(p[idx,backs]-y[idx,backs])
        errors[method] = np.asarray([err[[r['family']==f for r in rows]].mean() for f in families])
        balanced = float(np.mean([((cls[sel]!='绿')==switch[sel]).mean() for sel in
                         [valid & switch,valid & ~switch]])) if min(counts)>0 else None
        scores[method] = dict(mae=float(err.mean()),balanced_accuracy=balanced,
            exact_complete_color=int((cls==obs).sum()),target_mae=dict(zip(prior.TARGETS,np.abs(p-y).mean(0).tolist())))
    draws = np.random.default_rng(SEED).integers(len(families),size=(4000,len(families)))
    ci = np.quantile(np.stack([(errors[m]-errors['relational'])[draws].mean(1) for m in prior.METHODS[:-1]]).min(0),[.025,.975]).tolist()
    vs = min(scores[m]['mae'] for m in prior.METHODS[:-1])
    gain = 1-scores['relational']['mae']/vs if vs>0 else None
    ba = scores['relational']['balanced_accuracy']
    delta = ba-max(scores[m]['balanced_accuracy'] for m in prior.METHODS[:-1]) if ba is not None else None
    status = 'inconclusive' if min(counts)<12 or gain is None else 'passed' if gain>=.10 and ci[0]>0 and delta>=.05 else 'failed'
    return dict(status=status,mae_gain=gain,mae_gain_ci95=ci,balanced_accuracy_gain=delta,
                valid_green_other=counts,noncolor=len(obs)-sum(counts),methods=scores)


def future_plan(qs,source,hashes):
    plan = prior.read(prior.SOURCE/'protocol.json')
    q_sha = file_sha(OUT/'questions.jsonl')
    predict_sha = file_sha(OUT/'predictions.private.jsonl')
    script = file_sha(Path(__file__))
    args = ['measure']
    plan.update(title='新交接与核对正文的前缀分界预测确认',criteria=RULE,principle='新实体组合、新正文；先封存四法逐题预测，再用同一快照采集。',
        hypothesis='关系模型优于最强基线预测完整颜色切换及备选支持分差。',objective='前瞻验证可见前缀能否预测新格式中的成功和错误。',
        alternatives='有限句式共享字段、绿色先验、角色行序、命名构件和位置解释预测。',execution_args=args,entrypoint_sha256=script)
    plan['family_ids'] = sorted({'status-prefix-'+digest([q['obj']])[:24] for q in qs})
    plan['dataset'].update(id='status-prefix-prospective-'+q_sha[:12],revision='v1',exposure='新材料未测，旧模型面板已暴露；公开示例、旧锁箱均不参与确认。',
        content_sha256=digest([q['input_sha256'] for q in qs]),questions_file_sha256=q_sha,
        split_manifest_sha256=digest([[q['family'],q['frame']] for q in qs]))
    plan['acquisition'].update(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=q_sha,
        entrypoint_sha256=script,environment_sha256=digest(runtime_identity()),code_sha256=digest(hashes),seed=SEED)
    plan['acquisition']['generation']['script_args']=args
    plan['analysis'].update(method_version='status-prefix-prospective-v1',scoring_sha256=script,code_sha256=digest(hashes),
        selection=dict(source_receipt=source,forecast_sha256=predict_sha,source_hashes=hashes,bootstrap=4000,
        max_gpu_seconds=1800,method_targets=prior.TARGETS,minimum_per_actual_class_and_frame=12,old_behavior_gate_separate=True))
    validate_plan(plan)
    return plan


def prepare(client):
    checked_dir(OUT,40*2**20,operation='封存前瞻预测')
    source = check_parent(client)
    if (OUT/'server-receipt.json').exists():
        remote = client.request('/runs/'+PREP+'/receipt?verify=true')
        assert remote['readback_verified'] and remote['receipt_sha256']==prior.read(OUT/'server-receipt.json')['receipt_sha256']
        return
    hashes = identities()
    plan = prior.read(prior.SOURCE/'protocol.json')
    plan.update(title='同状态字段前缀预测·独立确认材料与预测封存',objective='使用旧训练真值冻结四种预测器在新材料上的逐题预测。',
        principle='仅用父档拟合原冻结预测器，在未运行的新前缀上封存四组数值。',
        hypothesis='冻结算法、训练材料与可见输入即可重算所有事前预报。',alternatives='材料有重叠、因果位置移动或身份不一致。',
        entrypoint_sha256=file_sha(Path(__file__)),execution_args=['prepare'],
        criteria='384 个新输入、96 个实体家族、2×6×2×2 配平；冻结预测先于任何新模型测量。')
    plan['analysis'].update(method_version='status-prefix-prospective-preparation-v1',code_sha256=digest(hashes),
        scoring_sha256=file_sha(Path(__file__)),selection=dict(seed=SEED,source=source,frames=FRAMES,criteria=RULE,preparation_only=True))
    if not (OUT/'registration.json').exists():
        pre = prior.read(OUT/'preflight.json') if (OUT/'preflight.json').exists() else client.preflight(plan)
        assert pre['plan_sha256']==digest(plan) and not any('same_analysis_key' in m['reasons'] for m in pre['matches'])
        save(OUT/'preflight.json',pre)
        reg = client.start(pre,PREP,'analysis_only','复用已归档的同一采集用于训练；独立封存新格式的四组事前预测，不运行模型。',prior.PARENT)
        save(OUT/'registration.json',reg)
    assert prior.read(OUT/'registration.json')['plan_sha']==digest(plan)
    save(OUT/'protocol.json',plan)
    roles = {'protocol.json':'protocol','questions.jsonl':'questions','predictions.private.jsonl':'case_results',
        'proposal.json':'protocol','proposal-preflight.json':'reproducibility','conclusion.json':'results',
        'preparation.log':'log','reproducibility.json':'reproducibility'}
    for rel,sha in hashes.items():
        path = prior.ROOT/rel
        shutil.copyfile(path,OUT/path.name)
        roles[path.name]='script'
    try:
        qs = material()
        put_lines(OUT/'questions.jsonl',qs)
        predicted = forecasts(qs)
        put_lines(OUT/'predictions.private.jsonl',predicted)
        design = future_plan(qs,source,hashes)
        save(OUT/'proposal.json',design)
        check = client.preflight(design)
        assert not any('same_acquisition_key' in m['reasons'] for m in check['matches'])
        save(OUT/'proposal-preflight.json',check)
        report = dict(state='proposed',access='private controlled evaluation',gpu_started=False,model_forwards=0,
            intervention=False,rows=len(qs),families=len({q['family'] for q in qs}),methods=prior.METHODS,
            input_length_range=[min(len(q['input_ids']) for q in qs),max(len(q['input_ids']) for q in qs)],
            predictions_sha256=design['analysis']['selection']['forecast_sha256'],plan_sha256=digest(design),
            fresh_entity_combinations=True,shared_name_components=[len(PREFIXES),len(OBJECTS)],status_pairs=192,
            limitations='两种新正文共享键值语法、绿为现行，实体名来自12×8组合。未取得新样本结果。')
        status = 'completed'
    except (Exception,KeyboardInterrupt) as exc:
        report = {'state':'preparation_failed','error':type(exc).__name__+': '+str(exc),'gpu_started':False}
        status = 'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed'
    prov = prior.read(prior.OUT/'reproducibility.json')['provenance'] | {'seed':SEED,'git_sha':prior.git_value('rev-parse','HEAD'),
        'git_dirty':bool(prior.git_value('status','--porcelain','--untracked-files=normal'))}
    save(OUT/'conclusion.json',dict(report,provenance=prov))
    save(OUT/'reproducibility.json',dict(provenance=prov,source_sha256=hashes,training_parent=prior.PARENT,
        training_receipt=prior.PARENT_SHA,forecast_parent=prior.RUN,forecast_parent_receipt=source))
    (OUT/'preparation.log').write_text(json.dumps(report,ensure_ascii=False)+'\n',encoding='utf-8')
    save(OUT/'artifacts.json',dict(schema='research_test_files.v1',files=[
        dict(path=n,role=r,retention='core') for n,r in roles.items() if (OUT/n).is_file()]))
    rec = client.submit(PREP,OUT/'artifacts.json',status,json.dumps(report,ensure_ascii=False))
    print(status,report,rec['receipt_sha256'],flush=True)
    if status!='completed' or not rec['readback_verified'] or rec['missing_core_roles']:
        raise SystemExit(1)


def measure():
    # The center routine runner registers the acquisition before launching this entry point.
    work = checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),80*2**20)
    qfile = Path(os.environ['AI2050_TEST_QUESTIONS'])
    proposal = prior.read(OUT/'proposal.json')
    rec = prior.read(OUT/'server-receipt.json')
    proof = {a['name']:a['sha256'] for a in rec['artifacts']}
    assert rec['readback_verified'] and proof['proposal.json']==file_sha(OUT/'proposal.json')
    freeze = proposal['analysis']['selection']
    assert freeze['source_hashes']==identities() and proof['questions.jsonl']==file_sha(qfile)
    assert proof['predictions.private.jsonl']==file_sha(OUT/'predictions.private.jsonl')==freeze['forecast_sha256']
    marker = prior.read(prior.SOURCE/'freeze.json')
    assert file_sha(native.panel.MODEL/'tokenizer.json')==marker['tokenizer_sha256']==proposal['acquisition']['tokenizer_sha256']
    assert marker['model_snapshot']==proposal['acquisition']['model_snapshot']
    qs = prior.lines(qfile)
    pred = {r['case_id']:r for r in prior.lines(OUT/'predictions.private.jsonl')}
    assert len(pred)==len(qs)==384 and all(pred[q['case_id']]['input_sha256']==q['input_sha256'] for q in qs)
    rows,resources = native.acquire(work,qs,marker)
    metrics = {f:score_frame([r for r in rows if r['frame']==f],pred) for f in FRAMES}
    with patch.dict(native.FRAMES,FRAMES,clear=True):
        behavior = native.summarize(rows)
    save(work/'conclusion.json',dict(frames=metrics,passed=all(m['status']=='passed' for m in metrics.values()),
        actual_behavior=behavior,resources=resources,prediction_sha256=freeze['forecast_sha256'],intervention=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=('prepare','measure'))
    parser.add_argument('--token-file',type=Path)
    args = parser.parse_args()
    if args.task=='prepare':
        prepare(Client(token_file=args.token_file))
    else:
        measure()
