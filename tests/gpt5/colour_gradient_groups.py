"""Reanalyse verified unprompted CoDa colour-margin gradients by object family."""

from collections import defaultdict
from pathlib import Path
import shutil

import numpy as np

import b39_role_execute as execution
import b39_role_panel as panel
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest


OUT = panel.HERE/'result/colour_gradient_groups_v1'
SOURCE = panel.HERE/'result/routine-work/run-a14e8pwn'
CAUSAL = panel.HERE/'result/routine-work/run-7tfvu44i'
METHOD = 'unprompted-colour-gradient-group-transfer.v1'
SEED = 365501
K = 32
MIN_FIT = 3
MIN_EVAL = 4
RULE = dict(seed=SEED,k=K,min_fit=MIN_FIT,min_eval=MIN_EVAL,
    scope='已归档 CoDa Single 无色名提示训练对象；父档已曝光，本轮对象级重划分只作回测',
    rank='题面外部颜色实测标注，r=A×目标色与最强竞争色分差梯度；目标组平均 r 减等权异色组平均 r，保留目标均值正的单元',
    split='按标准化物名隔离；每色按哈希排序，奇偶配平；仅用发现家族问法0提名，留出家族的两问法汇报，问法1为主',
    comparators='等预算发现集按颜色等权的通用梯度组、父档仅由权重得出的固定组；不使用含留出对象的全数据平均',
    screen='发现和留出至少各4个家族。每问法的目标组贡献为正，本色减异色的特异度超出通用组和固定权重组。阈值仅候选筛查，非因果或显著性验收。',
    control='逐题保留真实首词与颜色参照，分开报告词表分差和人类颜色，未参与任何确认集或锁箱。')


def verified(client, folder, names):
    local = panel.read(folder/'server-receipt.json')
    remote = client.request('/runs/'+local['run_id']+'/receipt?verify=true')
    if not remote['readback_verified'] or remote['receipt_sha256']!=local['receipt_sha256']:
        raise ValueError('parent receipt did not verify')
    declared = {a['name']:a['sha256'] for a in remote['artifacts']}
    for name in names:
        if panel.file_sha(folder/name)!=declared[name]:
            raise ValueError(f'parent artifact hash differs: {name}')
    return dict(run=local['run_id'],receipt=local['receipt_sha256'],files={n:declared[n] for n in names})


def register(client, source, causal):
    old = panel.read(SOURCE/'protocol.json')
    code = panel.file_sha(Path(__file__))
    analysis = dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),
                    selection=RULE|dict(source=source,causal_reference=causal),
                    required_artifact_roles=[*execution.CORE,'native_field'])
    plan = old | dict(title='真实物体颜色回忆 · 分颜色梯度组跨物名复算',
        objective='查找支持物体典型色答案的原生神经元组并与通用输出组比较。',
        principle='按人类典型色锚定对比输出，用带符号激活梯度在留出物名和问法检验组选择。',
        hypothesis='固定同色候选组在留出家族更支持本色，超出通用梯度和只看权重组。',
        alternatives='颜色词输出敏感、通用格式、首词读出、物体和标签先验，不等同颜色记忆存放位置。',
        criteria=RULE['screen'],analysis=analysis)
    run = 'q14-object-colour-gradient-groups-'+digest(plan)[:16]
    save(OUT/'protocol.json',plan)
    check = client.preflight(plan)
    save(OUT/'preflight.json',check)
    recent = client.request('/runs?method='+METHOD+'&limit=10')
    save(OUT/'method-lookup.json',recent)
    if any('same_analysis_key' in item['reasons'] for item in check['matches']):
        raise ValueError('matching gradient group analysis already exists')
    reg = client.start(check,run,'analysis_only',
                       '复用归档自然问色的原生梯度，不按实际首词分组。新增按外部颜色的固定物名划分和等预算比较。',source['run'])
    if reg['state']!='running' or reg['id']!=run or reg['acquisition_key']!=check['acquisition_key']:
        raise ValueError('analysis registration mismatch')
    save(OUT/'registration.json',reg)
    return run,len(check['matches'])


def best(values):
    return np.argsort(-values,kind='stable')[:K]


def read_fields():
    questions = {r['case_id']:r for r in panel.lines(SOURCE/'questions.jsonl')}
    results = {r['case_id']:r for r in panel.lines(SOURCE/'case_results.jsonl')}
    with np.load(SOURCE/'training-attribution.npz',allow_pickle=False) as archive:
        row_ids, data, static = archive['ids'].tolist(), archive['scores'].astype(float), archive['static']
    rows = [questions[key] for key in row_ids]
    if data.shape!=(230,17408) or len(set(row_ids))!=230 or not np.isfinite(data).all():
        raise ValueError('unexpected archived native gradient shape or values')
    if any(r['split']!='train' or r['source']!='CoDa' or r['group']!='Single' or r['lexical'] for r in rows):
        raise ValueError('source includes a prompt outside the declared branch')
    families = defaultdict(dict)
    for i,q in enumerate(rows):
        family = families[q['noun'].strip().casefold()]
        if q['frame'] in family or (family and rows[next(iter(family.values()))]['expected']!=q['expected']):
            raise ValueError('conflicting case identity or label within a noun family')
        family[q['frame']] = i
    if any(set(v)!={0,1} for v in families.values()):
        raise ValueError('an archived noun does not have exactly two frames')
    colors = defaultdict(list)
    for name,idx in families.items():
        colors[rows[idx[0]]['expected']].append(name)
    return rows,results,data,static,families,colors


def analyse():
    rows,results,data,static,families,colors = read_fields()
    splits = {}
    for label,names in sorted(colors.items()):
        order = sorted(names,key=lambda n:digest([SEED,label,n]))
        splits[label] = {'fit':order[::2],'holdout':order[1::2]}
    eligible = [c for c,p in splits.items() if len(p['fit'])>=MIN_FIT]
    def subset(label,part,frame):
        return np.asarray([families[n][frame] for n in splits[label][part]],dtype=int)
    def mean(label,part,frame):
        return data[subset(label,part,frame)].mean(0)
    fit = {c:mean(c,'fit',0) for c in eligible}
    pooled = best(np.mean(list(fit.values()),axis=0))
    weight = best(static)
    candidates = {}
    for color in eligible:
        back = np.mean([s for c,s in fit.items() if c!=color],axis=0)
        candidates[color] = best(np.where(fit[color]>0,fit[color]-back,-np.inf))
        if not np.all(fit[color][candidates[color]]>0):
            raise ValueError('fewer than 32 discovery units with positive target signal')
    locked = dict(block=39, candidates={c:v.tolist() for c,v in candidates.items()},
                  pooled=pooled.tolist(),static=weight.tolist(),splits=splits)
    save(OUT/'frozen-groups.json',locked)
    measured = []
    summaries = {}
    for color,names in splits.items():
        n_fit,n_holdout = (len(names[part]) for part in ('fit','holdout'))
        summaries[color] = dict(n_fit=n_fit,n_holdout=n_holdout,holdout_screen='too_few_objects')
        if min(n_fit,n_holdout)<MIN_EVAL:
            continue
        other_labels = [c for c,p in splits.items() if c!=color and len(p['holdout'])>=MIN_EVAL]
        group = candidates[color]
        def report(frame,units):
            t = data[subset(color,'holdout',frame)][:,units].sum(1)
            b = np.mean([mean(c,'holdout',frame)[units].sum() for c in other_labels])
            return dict(own=float(t.mean()),positive=int((t>0).sum()),background=float(b),specificity=float(t.mean()-b))
        matrix = {}
        for frame in (0,1):
            matrix[str(frame)]={name:report(frame,idx) for name,idx in
                                [('candidate',group),('pooled',pooled),('static',weight)]}
            for i in subset(color,'holdout',frame):
                q=rows[i];r=results[q['case_id']]
                measured.append(dict(case_id=q['case_id'],object=q['noun'],frame=frame,expected=color,actual=r['output'],
                                     correct=r['correct'],own=float(data[i,group].sum()),pooled=float(data[i,pooled].sum()),
                                     static=float(data[i,weight].sum())))
        passed = all(m['candidate']['own']>0 and m['candidate']['specificity']>
                     max(m['pooled']['specificity'],m['static']['specificity']) for m in matrix.values())
        summaries[color].update(holdout_screen='candidate' if passed else 'did_not_outperform',frames=matrix)
    panel.atomic(OUT/'case_results.jsonl',b''.join(panel.canonical(r) for r in measured))
    panel.atomic(OUT/'questions.jsonl',b''.join(panel.canonical(r) for r in rows))
    return dict(by_color=summaries,question_count=len(rows),family_count=len(families),scored_heldout=len(measured),
                block=39,model_forwards=0,interventions=0,
                overlap={c:{d:len(set(u)&set(v)) for d,v in candidates.items()} for c,u in candidates.items()},
                historical_candidates=panel.read(CAUSAL/'frozen-candidates.json'),
                prior_transfer=panel.read(CAUSAL/'conclusion.json'))


def main():
    dest = panel.check_write(OUT,20*2**20,operation='颜色神经元组复用归因')
    dest.mkdir(exist_ok=False)
    client = execution.connection()
    parents = verified(client,SOURCE,('questions.jsonl','protocol.json','case_results.jsonl','training-attribution.npz'))
    causal = verified(client,CAUSAL,('frozen-candidates.json','conclusion.json'))
    run,n = register(client,parents,causal)
    print(f'{run} registered, {n} similar records',flush=True)
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    save(OUT/'reproducibility.json',dict(parents=parents,causal_reference=causal,model_forwards=0,original_lockbox_access=False))
    result = analyse()
    save(OUT/'conclusion.json',result)
    panel.atomic(OUT/'worker.log',f'Registered then scored {result["scored_heldout"]} archived cases. CPU only.\n'.encode())
    execution.receipt(client,OUT,run,'completed',dict(heldout_cases=result['scored_heldout'],model_forwards=0,
                                                      groups_considered=len(result['by_color'])))


if __name__=='__main__':
    main()
