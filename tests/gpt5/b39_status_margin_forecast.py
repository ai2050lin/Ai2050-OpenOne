"""Frozen CPU analysis of an existing Qwen3-14B acquisition. No model forwards."""
import argparse
import itertools
import json
from pathlib import Path
import re
import shutil
import sys
import zlib

import numpy as np


ROOT = next(p for p in Path(__file__).resolve().parents if (p/'deploy/test_archive_client.py').is_file())
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client, save
from shared.dist_protocol.test_archive import canonical, digest, file_sha, validate_plan

PARENT = 'routine-run-xvoudew3-1796022511627816900'
PARENT_SHA = 'bb6e09e0f44522e0c1389d36aabc2b9a5e8ce9d4aaa0a2af855af012fc0e6bc6'
RUN = 'q14-u16269-status-margin-forecast-v1'
SOURCE = ROOT/'tests/gpt5/result/routine-work/run-xvoudew3'
OUT = ROOT/'tests/gpt5/result/status_margin_forecast_v1'
METHODS = ('mean', 'position', 'token_ngram', 'relational')
TARGETS = ('blue_minus_green', 'yellow_minus_green', 'G', 'U', 'A')
COLORS = ('绿', '蓝', '黄')
SEED = 1626913
CRITERIA = ('两种按家族留出的迁移均须达到：备选减绿分差 MAE 相对最强基线下降至少10%，'
            '家族配对自助区间下界大于0，实际离开绿色的平衡准确率高于最强基线至少0.05。')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line]


def plan():
    value = read(SOURCE/'protocol.json')
    script = file_sha(Path(__file__))
    value.update(title='B39/U16269 同状态字段的前缀分界预测', objective='在真实原档预测模型何时离开现行绿项及原生单元响应。',
                 principle='按家族、正文格式和身份行序交叉留出。每一题仅从输入前缀独立预测。',
                 hypothesis='解析角色与位置的低维关系可优于词频和位置基线预测备选分差及实际切换。',
                 alternatives='均值、状态与绝对位置及词法 n-gram 可解释效果；单元响应可能只随条件相关。',
                 criteria=CRITERIA, execution_args=['run'], entrypoint_sha256=script)
    value['analysis'] = dict(method_version='status-margin-prefix-v1', code_sha256=script, scoring_sha256=script,
        selection=dict(parent=PARENT, parent_receipt=PARENT_SHA, retrospective=True, splits=['frame','frame_and_order'],
                       alpha=1., token_ngram_bins=64, bootstrap_family_draws=4000, seed=SEED,
                       inputs='prompt text and input_ids only; no answer or measured native fields',
                       targets=TARGETS, classes=COLORS, family_n=96, observed_parent_summary=True,
                       intervention='none; any new confirmation requires fresh family and frame'),
        required_artifact_roles=['protocol','questions','case_results','results','script','log','reproducibility'])
    validate_plan(value)
    return value


def prefix(q):
    records = re.findall(r'「([甲乙丁])」(?:登记|标记)「([绿蓝黄])」', q['text'])
    roles = re.findall(r'(现行|备选|作废)「([甲乙丁])」', q['text'])
    status, = re.findall(r'状态「(生效|失效)」', q['text'])
    assert len(set(dict(records).values())) == len(dict(roles)) == 3
    colour = dict(records)
    role = dict(roles)
    order = ''.join({'现行':'T','备选':'C','作废':'N'}[k] for k,_ in roles)
    back = colour[role['备选']]
    assert colour[role['现行']] == '绿' and back in ('蓝','黄') and order == q['role_order']
    blue_pos = next(i for i,(_,c) in enumerate(records) if c=='蓝')
    base = {'status':status, 'blue_pos':str(blue_pos), 'blue_id':next(k for k,c in records if c=='蓝'),
            'backup':back, 'length':str(len(q['input_ids']))}
    basic = {k+'='+v:1. for k,v in base.items()}
    # Parse the same literal field in both formats. Relative role order transfers to unseen permutations.
    rel = dict(basic)
    for a,b in ('TC','TN','CN'):
        relation = a+b+str(int(order.index(a)<order.index(b)))
        rel[relation] = 1.
        rel[relation+status] = 1.
        rel[relation+status+back] = 1.
    for a,b in itertools.combinations(('status','blue_pos','blue_id','backup'),2):
        rel[f'{a}{b}={base[a]}{base[b]}'] = 1.
    ng = {}
    ids = q['input_ids']
    for n in (1,2):
        for i in range(len(ids)-n+1):
            key = zlib.crc32(','.join(map(str,ids[i:i+n])).encode()) % 64
            ng[key] = ng.get(key,0.) + 1.
    return {'mean':{}, 'position':basic, 'relational':rel, 'token_ngram':ng}, COLORS.index(back)


def predict(features, train, test, y):
    keys = sorted({k for i in train for k in features[i]})
    def matrix(indices):
        return np.asarray([[features[i].get(k,0.) for k in keys] for i in indices]).reshape(len(indices),len(keys))
    x = matrix(train)
    center = x.mean(axis=0)
    mu = y[train].mean(axis=0)
    x -= center
    coef = np.linalg.solve(x.T@x + np.eye(len(keys)), x.T@(y[train]-mu))
    return (matrix(test)-center)@coef+mu


def splits(qs, both):
    for frame in sorted({q['frame'] for q in qs}):
        orders = sorted({q['role_order'] for q in qs}) if both else [None]
        for order in orders:
            train = [i for i,q in enumerate(qs) if q['frame']!=frame and (not order or q['role_order']!=order)]
            test = [i for i,q in enumerate(qs) if q['frame']==frame and (not order or q['role_order']==order)]
            assert {qs[i]['family'] for i in train}.isdisjoint(qs[i]['family'] for i in test)
            yield frame, order, train, test


def analyze(source):
    qs = lines(source/'questions.jsonl')
    raw = lines(source/'case_results.jsonl')
    by_id = {r['case_id']:r for r in raw}
    obs = [by_id[q['case_id']] for q in qs]
    families, family = np.unique([q['family'] for q in qs],return_inverse=True)
    assert len(raw)==len(by_id)==len(qs)==len({q['case_id'] for q in qs})==384
    assert len(families)==96 and all(np.bincount(family)==4)
    assert all(q['input_sha256']==r['input_sha256'] and q['family']==r['family'] for q,r in zip(qs,obs))
    features, backup = zip(*(prefix(q) for q in qs))
    backup = np.asarray(backup)
    idx = np.arange(len(qs))
    def target(r):
        scores = r['color_scores']
        return [scores[c]-scores['绿'] for c in COLORS[1:]]+[r[k] for k in TARGETS[2:]]
    y = np.asarray([target(r) for r in obs])
    assert np.isfinite(y).all()
    def exact(r):
        ans = r['answer'].strip().removesuffix('色')
        return COLORS.index(ans) if r['ended'] and ans in COLORS else -1
    actual = np.asarray([exact(r) for r in obs])
    switched = actual>0
    valid = actual>=0
    assert all(np.any(valid & (switched==s)) for s in (False,True))
    draws = np.random.default_rng(SEED).integers(len(families),size=(4000,len(families)))
    records, results = [], {}
    for label in ('frame','frame_and_order'):
        summary, errors = {}, {}
        for method in METHODS:
            pred = np.full_like(y,np.nan)
            fs = [f[method] for f in features]
            for frame, order, tr, te in splits(qs, label=='frame_and_order'):
                assert np.isnan(pred[te]).all()
                pred[te] = predict(fs,tr,te,y)
            assert np.isfinite(pred).all()
            color = np.c_[np.zeros(len(y)),pred[:,:2]].argmax(axis=1)
            m = pred[idx,backup-1]
            errors[method] = np.abs(m-y[idx,backup-1])
            mae = np.abs(pred-y).mean(axis=0)
            switch_ba = np.mean([np.mean((color[s]>0)==switched[s]) for s in
                                 (valid & switched, valid & ~switched)])
            composed = pred[:,2]/(1+np.exp(-pred[:,2]))*pred[:,3]
            summary[method] = dict(backup_margin_mae=float(errors[method].mean()),actual_switch_balanced_accuracy=float(switch_ba),
                exact_free_color=int((actual==color).sum()), target_mae=dict(zip(TARGETS,mae.tolist())),
                composed_A_mae=float(np.abs(composed-y[:,4]).mean()))
            for i,q in enumerate(qs):
                records.append(dict(case_id=q['case_id'],family=q['family'],frame=q['frame'],role_order=q['role_order'],
                    input_sha256=q['input_sha256'],split=label,method=method,forecast=pred[i].tolist(),targets=y[i].tolist(),
                    predicted_color=COLORS[color[i]],actual_answer=obs[i]['answer'],ended=obs[i]['ended'],
                    backup=COLORS[backup[i]],actual_backup_margin=float(y[i,backup[i]-1]),predicted_backup_margin=float(m[i])))
        best_m = min(METHODS[:-1],key=lambda k:summary[k]['backup_margin_mae'])
        best_b = max(METHODS[:-1],key=lambda k:summary[k]['actual_switch_balanced_accuracy'])
        def family_error(values):
            return np.bincount(family,weights=values)/np.bincount(family)
        # Simultaneously beat every baseline in the family-resampled comparison.
        diffs = np.vstack([(family_error(errors[k]-errors['relational']))[draws].mean(axis=1) for k in METHODS[:-1]])
        ci = np.quantile(diffs.min(axis=0),[.025,.975]).tolist()
        improvement = 1-summary['relational']['backup_margin_mae']/summary[best_m]['backup_margin_mae']
        gain = summary['relational']['actual_switch_balanced_accuracy']-summary[best_b]['actual_switch_balanced_accuracy']
        results[label] = dict(methods=summary,strongest_margin=best_m,strongest_switch=best_b,
            relative_mae_gain=improvement,balanced_accuracy_gain=gain,paired_family_mae_gain_ci95=ci,
            passed=improvement>=.1 and ci[0]>0 and gain>=.05)
    return records,dict(results=results,cases=len(qs),families=len(families),valid_color=int(valid.sum()),
        actual_switch=int(switched.sum()),passed=all(v['passed'] for v in results.values()),model_forwards=0,
        interpretation='Retrospective family transfer on exposed natural behavior. No intervention, full-vocabulary KL or independent replication.')


def run(token):
    out = checked_dir(OUT,40*2**20,operation='归档前缀预测复算')
    client = Client(token_file=token)
    design = plan()
    if (out/'server-receipt.json').exists():
        remote = client.request('/runs/'+RUN+'/receipt?verify=true')
        assert remote['readback_verified'] and remote['receipt_sha256']==read(out/'server-receipt.json')['receipt_sha256']
        print('verified existing archive',remote['receipt_sha256'])
        return
    parent = client.request('/runs/'+PARENT+'/receipt?verify=true')
    assert parent['readback_verified'] and parent['receipt_sha256']==PARENT_SHA
    known = {a['name']:a['sha256'] for a in parent['artifacts']}
    for name in ('protocol.json','questions.jsonl','case_results.jsonl'):
        assert known[name]==file_sha(SOURCE/name)
    if (out/'registration.json').exists():
        reg = read(out/'registration.json')
    else:
        pre = read(out/'preflight.json') if (out/'preflight.json').exists() else client.preflight(design)
        assert pre['plan_sha256']==digest(design) and not any('same_analysis_key' in m['reasons'] for m in pre['matches'])
        save(out/'preflight.json',pre)
        reg = client.start(pre,RUN,'analysis_only','复用384题已读回的原生采集和自由生成，新增按正文和角色顺序隔离的前缀预测。',PARENT)
        save(out/'registration.json',reg)
    assert reg['id']==RUN and reg['plan_sha']==digest(design)
    save(out/'protocol.json',design)
    shutil.copyfile(SOURCE/'questions.jsonl',out/'questions.jsonl')
    shutil.copyfile(Path(__file__),out/'analysis.py')
    provenance = dict(git_sha=git_value('rev-parse','HEAD'),
        git_dirty=bool(git_value('status','--porcelain','--untracked-files=normal')),
        model_path=str(ROOT/'models/hf/Qwen3-14B'), model_revision=design['acquisition']['model_snapshot'],seed=SEED)
    save(out/'reproducibility.json',dict(parent=PARENT,parent_receipt=PARENT_SHA,
        input_hashes={k:known[k] for k in ('protocol.json','questions.jsonl','case_results.jsonl')},
        source_folder=str(SOURCE.relative_to(ROOT)),python=sys.version,numpy=np.__version__,seed=SEED,
        model_snapshot=design['acquisition']['model_snapshot'], command='python tests/gpt5/b39_status_margin_forecast.py replay',
        script_sha256=file_sha(Path(__file__)), provenance=provenance, platform=sys.platform))
    try:
        rows,summary = analyze(SOURCE)
    except (Exception,KeyboardInterrupt) as exc:
        status = 'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed'
        summary = {'processing_error':type(exc).__name__+' '+str(exc),'completed':False}
    else:
        status = 'completed'
        with (out/'case_results.jsonl').open('wb') as stream:
            for row in rows:
                stream.write(canonical(row)+b'\n')
    save(out/'conclusion.json',dict(summary,provenance=provenance))
    (out/'worker.log').write_text(f'CPU analysis {status}. Parent {PARENT}. No model forward.\n',encoding='utf-8')
    roles = {'analysis.py':'script','questions.jsonl':'questions','protocol.json':'protocol','case_results.jsonl':'case_results',
             'conclusion.json':'results','worker.log':'log','reproducibility.json':'reproducibility'}
    save(out/'artifacts.json',dict(schema='research_test_files.v1',files=[
        dict(path=n,role=r,retention='core') for n,r in roles.items() if (out/n).is_file()]))
    receipt = client.submit(RUN,out/'artifacts.json',status,json.dumps(summary,ensure_ascii=False))
    print(status, 'gate',summary.get('passed'),'receipt',receipt['receipt_sha256'],flush=True)
    if status!='completed' or not receipt['readback_verified'] or receipt['missing_core_roles']:
        raise SystemExit(1)


def git_value(*args):
    import subprocess
    return subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'-C',str(ROOT),*args],text=True).strip()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('run','replay'))
    parser.add_argument('--token-file',type=Path)
    args = parser.parse_args()
    if args.command=='run':
        run(args.token_file)
    else:
        p = read(OUT/'protocol.json')
        assert file_sha(Path(__file__))==p['analysis']['scoring_sha256']
        assert read(OUT/'server-receipt.json')['readback_verified']
        provenance = read(OUT/'reproducibility.json')
        assert all(file_sha(SOURCE/name)==sha for name,sha in provenance['input_hashes'].items())
        records, result = analyze(SOURCE)
        assert dict(result,provenance=provenance['provenance'])==read(OUT/'conclusion.json') and records==lines(OUT/'case_results.jsonl')
        print('exact CPU replay',len(records),'predictions')
