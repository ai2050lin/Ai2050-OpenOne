"""Incremental colour prediction from two native positions on archived flower/fruit pairs."""
from collections import defaultdict
import json
from pathlib import Path
import shutil
from urllib.parse import urlencode

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
import plant_organ_crossed_b32 as parent
from green_source_shape_technical import (
    CENTER, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest,
    file_sha, read, readback, save, validate_plan, write_questions,
)
from white_source_shape_field_preflight import lines

HERE = Path(__file__).resolve().parent
OUT = HERE/'result/plant_organ_window_updates_v1'
RUN = 'plant-organ-window-updates-v1'
METHOD = 'plant-organ-window-updates.v1'
BLOCKS = [24, 27, 31]
WINDOWS = [(0, 1), (1, 2), (0, 2)]
FEATURES = {'start': [0, 1], 'organ': [0, 1, 2], 'answer': [0, 1, 3], 'both': [0, 1, 2, 3]}
RULE = dict(
    scope='Retrospective predictive decomposition on exposed genus-disjoint data. No GPU or candidate discovery.',
    target='Per genus and wording, center native logits over eleven registered colour groups separately for flower and fruit, then subtract flower from fruit.',
    predictors='Use direct RMS-normalized colour readout at both positions at window start; add change at organ only, answer only or both. B24 to B27, B27 to B31, B24 to B31. Train per-colour intercept and one slope per scaled feature on original 22 common-name discovery genera, fixed ridge 0.1 on mean squared residual. Evaluate once on 48 other genera in each of four panels.',
    gate='For each window and position, adding its delta to a model already containing the other delta must reduce mean genus MAE by >=10% and pass a paired exact one-sided sign test with ties removed, p*24<=0.05 in all four panels. No independent blind, physical accuracy or path-causality claim.',
    checks='Verify parent receipts, before-cue bits equal in all 192 pairs across 41 boundaries, reproduced answer-site readout at all selected blocks to 1e-9, final centred logits consistent with parent pair targets to 1e-9, no cross-cohort genus overlap.')


def source(client, location, needs, shards=False):
    loc = read(location/'run-location.json')
    live = client.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    if not live['readback_verified'] or live['receipt_sha256'] != read(location/'readback.json')['receipt_sha256']:
        raise ValueError('Private receipt mismatch')
    files = {r['name']: r['sha256'] for r in live['artifacts']}
    work = Path(read(Path(loc['record'])/'review.json')['scratch'])
    chosen = list(needs)
    if shards:
        chosen.extend(sorted(n for n in files if n.startswith('fields-')))
        if len(chosen)-len(needs) != 49:
            raise ValueError('Missing native fields')
    if any(file_sha(work/n) != files[n] for n in chosen):
        raise ValueError('Archived file identity mismatch')
    return work, dict(run=loc['run_id'], receipt=live['receipt_sha256'], files={n: files[n] for n in chosen})


def predict(train, held, target, cols):
    """Fit each slope across both genera and colours; intercept specific to colour."""
    mean = train.mean(0)
    scale = np.sqrt(np.mean((train-mean)**2, axis=(0, 1)))
    scale[scale == 0] = 1
    design = ((train-mean)/scale)[:, :, cols].reshape(-1, len(cols))
    avg = target.mean(0)
    response = (target-avg).ravel()
    beta = np.linalg.solve(design.T@design + 0.1*len(design)*np.eye(len(cols)), design.T@response)
    # Independent augmented least-squares solution detects scaling/shape regressions.
    check = np.linalg.lstsq(np.vstack([design, np.eye(len(cols))*np.sqrt(.1*len(design))]),
                            np.r_[response,np.zeros(len(cols))], rcond=None)[0]
    np.testing.assert_allclose(beta, check, rtol=1e-10, atol=1e-10)
    return avg+((held-mean)/scale)[:, :, cols]@beta


def report_score(work, old):
    qs, oq = lines(work/'questions.jsonl'), lines(old/'questions.jsonl')
    previous = lines(work/'pair-predictions.jsonl')
    with np.load(old/'layer-colour-readouts.npz', allow_pickle=False) as data:
        assert data['ids'].tolist() == [q['case_id'] for q in oq]
        ox = data['scores'][:, np.add(BLOCKS, 1), 1:3, :]
        oy = data['original']
    idx = {(q['family_id'],q['part']): i for i,q in enumerate(oq) if q['mode']=='common' and q['cohort']=='discovery'}
    training = sorted({k[0] for k in idx})
    old_pairs = np.array([[idx[g,p] for p in ('flower','fruit')] for g in training])
    tx = ox[old_pairs[:,1]]-ox[old_pairs[:,0]]
    ty = oy[old_pairs[:,1]]-oy[old_pairs[:,0]]
    choices = read(work/'protocol.json')['analysis']['selection']['choices']
    tids = sorted(set(sum(choices, [])))
    proj = parent.layers.local.matrix('lm_head.weight',tids)*parent.layers.local.matrix('model.norm.weight')
    groups = [[tids.index(t) for t in group] for group in choices]
    eps = read(parent.MDL/'config.json')['rms_norm_eps']
    x, prefix = [], []
    import hashlib
    for off in range(0,len(qs),8):
        with np.load(work/f'fields-{off//8:02}.npz',allow_pickle=False) as shard:
            batch = qs[off:off+8]
            assert shard['case_ids'].tolist()==[q['case_id'] for q in batch] and shard['sites'].tolist()==[q['sites'] for q in batch]
            bits = shard['hs']
            prefix.extend(hashlib.sha256(b[:,0].tobytes()).digest() for b in bits)
            h = parent.layers.local.unpack(bits[:,np.add(BLOCKS,1),1:3])
            logits = (h@proj.T)/np.sqrt((h*h).mean(-1,keepdims=True)+eps)
            lens = np.stack([logsumexp(logits[...,g],axis=-1) for g in groups],axis=-1)
            x.extend(lens-lens.mean(-1,keepdims=True))
        if off%96==0:
            print('Verified and decoded',off+8,'/',len(qs),flush=True)
    x = np.stack(x)
    res=lines(work/'case_results.jsonl')
    assert [r['case_id'] for r in res]==[q['case_id'] for q in qs]
    y=np.array([r['scores'] for r in res])
    y-=y.mean(-1,keepdims=True)
    with np.load(work/'answer-readouts.npz',allow_pickle=False) as data:
        assert data['ids'].tolist()==[q['case_id'] for q in qs]
        err=float(abs(data['scores'][:,np.add(BLOCKS,1)]-x[:,:,1]).max())
    ids={q['case_id']:i for i,q in enumerate(qs)}
    prs=np.array([[ids[k] for k in pair['ids']] for pair in previous])
    dx=x[prs[:,1]]-x[prs[:,0]]
    dy=y[prs[:,1]]-y[prs[:,0]]
    assert len(training)==22 and len(prs)==192 and len({p['genus'] for p in previous})==48
    assert set(training).isdisjoint(p['genus'] for p in previous) and len({i for arm in prs for i in arm})==384
    assert all(prefix[a]==prefix[b] for a,b in prs) and err<1e-9
    np.testing.assert_allclose(dy,[r['actual'] for r in previous],rtol=0,atol=1e-9)
    rows=[]
    for i,pair in enumerate(previous):
        arms=[qs[j] for j in prs[i]]
        rows.append({k:pair[k] for k in ('ids','genus','noun','alias','mode','frame','output','refs','correct')} |
                    dict(trace=dx[i].tolist(),actual=dy[i].tolist(),predictions={},prompts=[q['prompt'] for q in arms],
                         positions=[q['sites'][1:] for q in arms],token_ids=[[q['input_ids'][j] for j in q['sites'][1:]] for q in arms]))
    def features(arr,left,right):
        d=arr[:,right]-arr[:,left]
        return np.stack((arr[:,left,0],arr[:,left,1],d[:,0],d[:,1]),axis=-1)
    metrics={}
    for left,right in WINDOWS:
        span=f'B{BLOCKS[left]}-B{BLOCKS[right]}'
        f,h=features(tx,left,right),features(dx,left,right)
        predictions={k:predict(f,h,ty,v) for k,v in FEATURES.items()}
        for i,r in enumerate(rows):
            r['predictions'][span]={k:v[i].tolist() for k,v in predictions.items()}
        loss={k:np.abs(m-dy).mean(-1) for k,m in predictions.items()}
        panels={}
        for mode in ('common','latin'):
            for frame in (0,1):
                take=np.array([i for i,r in enumerate(rows) if r['mode']==mode and r['frame']==frame])
                assert len(take)==48 and len({rows[i]['genus'] for i in take})==48
                panel={}
                for site,other in [('organ','answer'),('answer','organ')]:
                    both,base=loss['both'][take],loss[other][take]
                    wins,n=int((both<base).sum()),int((both!=base).sum())
                    adj=min(1.,24*binomtest(wins,n,.5,alternative='greater').pvalue) if n else 1.
                    gain=float(1-both.mean()/base.mean())
                    worst=int(take[np.argmax(both-base)])
                    panel[site]=dict(gain=gain,adjusted_p=adj,wins=wins,n=n,passed=bool(gain>=.10 and adj<=.05),
                         largest_loss_genus=rows[worst]['genus'],mae_increase=float((loss['both']-loss[other])[worst]))
                panels[f'{mode}-{frame}']=dict(increments=panel,mae={k:float(v[take].mean()) for k,v in loss.items()})
        metrics[span]=dict(panels=panels,passed={s:all(p['increments'][s]['passed'] for p in panels.values()) for s in ('organ','answer')})
    write_questions(OUT/'case_results.jsonl',rows)
    save(OUT/'conclusion.json',dict(metrics=metrics,training_genera=len(training),transfer_genera=48,pairs=len(rows),prefix_equal=192,
         answer_readout_max_error=err,parent_behavior_gate=read(work/'conclusion.json')['behavior_gate'],new_gpu_seconds=0))
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    payload=dict(rows=rows,blocks=BLOCKS,colours=parent.layers.COLORS,limit=float(np.abs(dx).max()))
    html=(HERE/'plant_organ_window_replay.html').read_text(encoding='utf8').replace('/*PLOTLY*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    (OUT/'paired-3d.html').write_text(html.replace('__DATA__',json.dumps(payload).replace('</','<\\/')),encoding='utf8')


def main():
    checked_dir(OUT,64*2**20,operation='花果两位置累计更新的 CPU 复核')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        search={}
        for k,val in [('method',METHOD),('q','花果'),('q','双位置')]:
            res=cli.request('/runs?'+urlencode({k:val,'limit':100}))
            search[val]=dict(total=res['total'],ids=[i['id'] for i in res['items']])
        if search[METHOD]['total']:
            raise ValueError('Existing registration; reconcile before resuming')
        save(OUT/'centre-search.json',search)
    work,source1=source(cli,parent.OUT,('protocol.json','questions.jsonl','case_results.jsonl','answer-readouts.npz','pair-predictions.jsonl','conclusion.json'),True)
    old,source2=source(cli,parent.layers.OUT,('questions.jsonl','layer-colour-readouts.npz'))
    scripts=[Path(__file__), HERE/'plant_organ_window_replay.html']
    policy=dict(rules=RULE,parents=[source1,source2],scripts={p.name:file_sha(p) for p in scripts})
    if not (OUT/'registration.json').exists():
        plan=read(work/'protocol.json')
        plan.update(title='花果换词时器官词和答前位置的 B24 至 B31 更新',objective=RULE['target'],hypothesis='Answer-position updates add information conditional on organ-position updates.',
            principle=RULE['predictors'],criteria=RULE['gate'],alternatives='Shared residual changes, format, nonlinear readout or distance to output.',
            analysis=dict(method_version=METHOD,selection=policy,code_sha256=digest(policy['scripts']),scoring_sha256=digest(policy),required_artifact_roles=['questions','case_results','protocol','results','script','reproducibility','log']))
        validate_plan(plan)
        chk=cli.preflight(plan)
        if not any(m['run_id']==source1['run'] and 'same_acquisition_key' in m['reasons'] for m in chk['matches']):
            raise ValueError('Missing same acquisition reference')
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',chk)
        save(OUT/'registration.json',cli.start(chk,RUN,'analysis_only','条件于另一位置后逐窗比较，复用同株花果原场。',source1['run']))
    if policy!=read(OUT/'protocol.json')['analysis']['selection']:
        raise ValueError('Freeze mismatch')
    shutil.copyfile(work/'questions.jsonl',OUT/'questions.jsonl')
    status='completed'
    try:
        with threadpool_limits(limits=4):
            report_score(work,old)
        msg='All 24 conditional comparisons scored.'
    except Exception as exc:
        status='failed';msg=repr(exc)
        save(OUT/'conclusion.json',dict(status=status,error=msg))
    (OUT/'runtime.log').write_text(msg+'\n',encoding='utf8')
    files={'protocol.json':'protocol','preflight.json':'reproducibility','registration.json':'reproducibility','centre-search.json':'reproducibility',
           'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','runtime.log':'log','paired-3d.html':'derived'}
    for p in scripts:
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p.suffix=='.py' else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items() if (OUT/n).exists()]))
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json',status,msg)
    readback(center,OUT,RUN,receipt)
    print(status,receipt['receipt_sha256'],msg,flush=True)
    if status!='completed':
        raise RuntimeError(msg)


if __name__=='__main__':
    main()
