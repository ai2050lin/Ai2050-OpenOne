"""Confirm a prediction-qualified B36 group with native donor substitutions and matched controls."""

import json
from itertools import batched
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / 'deploy/storage_policy.json').is_file())
SCRIPT = ROOT / 'tests/glm5/color_atlas_mlp_causal.py'
sys.path[:0] = [str(ROOT), str(SCRIPT.parent)]

import color_atlas_gradient as readout
import color_atlas_frame_repair as frame_repair
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


OUT = ROOT / 'tests/glm5/result/color_atlas_mlp_causal_14b_v2'
BLOCK = readout.RECEIVER_BLOCK
SEED = 31053687
FRAMES = ('confirm', 'heldout_frame')
FAMILIES_PER_FRAME = 32
DOSE_RANGE = (.90, 1.10)
MIN_EFFECT = .10


def material(tokenizer):
    choices = {color: [tokenizer.encode(form, add_special_tokens=False)[0] for form in (color, color+'色')]
               for color in readout.COLORS}
    if any(len(tokenizer.encode(form, add_special_tokens=False)) != 1
           for color in choices for form in (color, color+'色')):
        raise ValueError('frozen color forms must remain single tokens')
    all_rows = []
    for f, split in enumerate(FRAMES):
        for i in range(FAMILIES_PER_FRAME):
            code = 730000 + 10000*f + i
            notes = random.Random(SEED + code).sample(readout.NOTES, len(readout.NOTES))
            target, early = i % 2, (i // 2) % 2 == 0
            length = ('standard', 'extended')[(i // 4) % 2]
            family = f'cc2-{split}-{i:03d}'
            pair = []
            for arm in range(2):
                assigned = readout.COLORS if arm == 0 else readout.COLORS[::-1]
                row = readout.prompt_for(tokenizer, code, target, assigned, notes, length,
                                         'register' if f == 0 else 'dispatch', early)
                if f == 1:
                    readout.new_frame(tokenizer, row, assigned, target)
                    frame_repair.repair_frame(tokenizer, row, assigned)
                if not 480 <= len(row['token']['ids']) <= readout.PAD_WIDTH:
                    raise ValueError(f'token budget failure at {family}')
                row.update(case_id=f'{family}-{arm}', family_id=family, split=split, arm=arm,
                           target=target, early=early, length=length, choices=choices, expected=assigned[target])
                pair.append(row)
            readout.validate_pair(pair)
            all_rows.extend(pair)
    return all_rows


def source_hashes():
    return frame_repair.sources() | {SCRIPT.relative_to(ROOT).as_posix(): file_sha(SCRIPT)}


def prepare(source, previous):
    from transformers import AutoTokenizer

    checked_dir(OUT, 2**30, operation='颜色 MLP 因果复查预算')
    report = json.loads((source/'conclusion.json').read_bytes())
    if report.get('passed_components', {}).get('mlp') is not True or not all(
            report.get('prediction', {}).get(split, {}).get('mlp', {}).get('passed') for split in FRAMES):
        raise ValueError('both gradient holdouts must pass for the frozen MLP group')
    failed = json.loads((previous/'conclusion.json').read_bytes())
    if any(failed.get('causal',{}).get(split,{}).get('matched_families') != 0 for split in FRAMES):
        raise ValueError('this repair requires a demonstrated failure to match the native group dose')
    candidate = report['candidate']['mlp']
    if len(candidate) != 8 or len(set(candidate)) != 8 or not all(0 <= index < 17408 for index in candidate):
        raise ValueError('invalid frozen receiver')
    tok = AutoTokenizer.from_pretrained(readout.MODEL, local_files_only=True)
    rows = material(tok)
    qpath = OUT/'questions.jsonl'
    readout.jsonl(qpath, rows)
    qsha, hashes, source_id = file_sha(qpath), source_hashes(), report['run_id']
    settings = {'source_run': source_id, 'source_result_sha256': file_sha(source/'conclusion.json'),
                'source_candidate_sha256': file_sha(source/'candidate.json'), 'candidate': candidate,
                'prior_unmatched_run': failed['run_id'], 'prior_result_sha256': file_sha(previous/'conclusion.json'),
                'source_files': hashes, 'families_per_frame': FAMILIES_PER_FRAME,
                'controls_rule': 'rotate the actual B36 post-MLP residual delta by 137 coordinates, flip alternating signs, match realized BF16 norms',
                'min_matched_family_fraction': .75, 'min_effect': MIN_EFFECT, 'dose_range': DOSE_RANGE,
                'native_restore_tolerance': .20, 'estimand': 'mean effect on correct-minus-other color margin; family-clustered paired CI'}
    plan = {
        'schema': 'research_test_plan.v1', 'kind': 'real',
        'title': '颜色绑定：B36 联合置换与同位等幅残差写入对照',
        'objective': '检验查询末位已过预测门的 B36 单元组，能否在新家族选择性改变红蓝预测。',
        'principle': '同家族颜色翻转作原生供体，对照在同层同查询位置旋转 BF16 后实际残差差值并交替变号；比较两个四单元组、联合八单元组与同址恢复。',
        'hypothesis': 'B36 联合置换改变正确颜色分差，效应超过等幅的同位残差扰动，恢复原值可以恢复输出。',
        'alternatives': '非特异的残差幅度、方向与剂量、词面位置、两子组冗余。等幅残差结果不代替同预算原生随机单元的必要性或充分性检验。',
        'criteria': '两句式分别按原行为门。每种句式至少75%家族两题剂量比均在0.90至1.10，恢复数值误差<=0.20且首token不变；联合相对等幅对照的分差损失>=0.10且95%家族区间下界>0。单子组与联合的交互只量化，不单独定义成功。',
        'domains': ['KN'], 'family_ids': ['context-color-binding', 'long-context-color-binding', 'native-mlp-readout'],
        'dataset': {'id': 'long-color-binding-14b-mlp-causal', 'revision': '2', 'case_count': len(rows),
                    'content_sha256': qsha, 'questions_file_sha256': qsha,
                    'split_manifest_sha256': digest([(r['family_id'],r['split']) for r in rows]),
                    'exposure': 'completely fresh entity IDs; same two frozen frames as gradient confirmation'},
        'acquisition': {'model_id': 'Qwen3-14B', 'model_snapshot': readout.SNAPSHOT, 'precision': 'native BF16; FP32 downstream dose',
                        'tokenizer_sha256': file_sha(readout.MODEL/'tokenizer.json'), 'questions_file_sha256': qsha,
                        'inputs_sha256': digest([r['token']['ids'] for r in rows]), 'code_sha256': digest(hashes),
                        'entrypoint_sha256': file_sha(SCRIPT), 'seed': SEED, 'environment_sha256': digest(runtime_identity()),
                        'generation': {'steps':1,'batch':readout.BATCH,'padding':readout.PAD_WIDTH,'script_args':['collect']},
                        'capture': {'layers':[BLOCK],'readouts':['last prompt token'],'boundary':'gate-times-up MLP activation before down projection',
                                    'targets':[f'B{BLOCK}/U{i}' for i in candidate]}},
        'analysis': {'method_version':'color-atlas-mlp-causal.v2','selection':settings,'code_sha256':digest(hashes),
                     'scoring_sha256':digest(settings),'required_artifact_roles':['questions','protocol','case_results','results','native_field']},
        'entrypoint_sha256':file_sha(SCRIPT),'execution_args':['collect'],
    }
    validate_plan(plan)
    save(OUT/'plan.json',plan)
    print(json.dumps({'plan_sha256':digest(plan),'source':source_id,'candidate':candidate,'views':len(rows)}),flush=True)


def treatments(model, layer, panel, chosen):
    t = model.t
    query = readout.select_site(panel['layers'][BLOCK], panel['c']).cuda()
    clean, _, native = readout.query_step(model, layer, panel, BLOCK, query)
    donor = native[np.arange(len(native)) ^ 1]
    edit = donor[:, chosen]
    baseline = native[:, chosen]
    joint = readout.substitute(native, chosen, edit)
    joint_output, _, _ = readout.query_step(model,layer,panel,BLOCK,query,
                                            lambda kind,a:joint if kind=='mlp' else a)
    delta = joint_output.float()-clean.float()
    sign = 1-2*(t.arange(clean.shape[-1],device=clean.device)%2)
    comparison = (clean.float()+delta.roll(137,dims=-1)*sign).to(clean.dtype)
    realized = comparison.float()-clean.float()
    dose = t.stack([delta.norm(dim=1),realized.norm(dim=1)],dim=-1).cpu().numpy()
    cosine = t.nn.functional.cosine_similarity(delta,realized,dim=1).cpu().numpy()
    variants = {
        'clean': native, 'first':readout.substitute(native, chosen[:4], edit[:,:4]),
        'last':readout.substitute(native, chosen[4:], edit[:,4:]), 'joint':joint,
        'control':native,'restore':readout.substitute(joint, chosen, baseline),
    }
    return variants, dose, cosine, comparison


def causal_batch(model, panels, settings, started):
    t = model.t
    variants = ('clean','first','last','joint','control','restore')
    state = [{v:readout.select_site(p['layers'][BLOCK],p['c']) for v in variants} for p in panels]
    fields, rows = [], []
    with t.no_grad():
        for j in range(BLOCK,len(model.layers)):
            readout.progress('B36 causal replay',j-BLOCK,len(model.layers)-BLOCK,started,model)
            with model.block(j) as layer:
                for i,(p,current) in enumerate(zip(panels,state,strict=True)):
                    if j == BLOCK:
                        values, dose, cosine, comparison = treatments(model, layer, p, settings['candidate'])
                        fields.append({'values':np.stack([values[v].cpu().float().numpy() for v in variants],axis=1),
                                       'dose':dose,'cosine':cosine})
                    for v,x in current.items():
                        if j==BLOCK and v=='control':
                            current[v]=comparison.cpu()
                            continue
                        def transform(kind, native):
                            return values[v] if j==BLOCK and kind=='mlp' else native
                        current[v] = readout.query_step(model,layer,p,j,x.cuda(),transform)[0].cpu()
        for i,(p,current) in enumerate(zip(panels,state,strict=True)):
            z = {v:model.logits(x.cuda()) for v,x in current.items()}
            for k,row in enumerate(p['rows']):
                clean_margin = float(readout.margin(t.as_tensor(p['baseline'],device='cuda'),row['choices'])[k])
                factor = 1 if row['expected']=='红' else -1
                values = {v:float(readout.margin(logits,row['choices'])[k]) for v,logits in z.items()}
                dose,control = fields[i]['dose'][k]
                rows.append({'case_id':row['case_id'],'family_id':row['family_id'],'split':row['split'],
                             'loss':{v:factor*(clean_margin-m) for v,m in values.items()},
                             'evaluation':values,'top1':{v:int(logits[k].argmax()) for v,logits in z.items()},
                             'clean_top1':int(p['baseline'][k].argmax()),'target_dose':float(dose),
                             'control_dose':float(control),'control_direction_cosine':float(fields[i]['cosine'][k])})
    return rows, np.concatenate([f['values'] for f in fields])


def evaluate(rows):
    exact = max(abs(r['loss'][key]) for r in rows for key in ('clean','restore')) <= .20
    exact = exact and all(r['top1']['clean']==r['top1']['restore']==r['clean_top1'] for r in rows)
    matched = [pair for pair in batched(rows,2) if all(r['target_dose'] >= .01
               and DOSE_RANGE[0]<=r['control_dose']/r['target_dose']<=DOSE_RANGE[1] for r in pair)]
    effects = np.asarray([[np.mean([r['loss'][key] for r in pair]) for key in ('joint','control','first','last')]
                          for pair in matched], dtype=float).reshape(-1,4)
    if not len(effects):
        return {'matched_families':0,'exact_restore':exact,'passed':False}
    advantage = effects[:,0]-effects[:,1]
    interaction = effects[:,0]-effects[:,2]-effects[:,3]
    interval = readout.ci(advantage)
    return {'matched_families':len(effects),'families':len(rows)//2,'exact_restore':exact,
            'joint_minus_control':float(advantage.mean()),'ci95':interval,
            'joint_mean':float(effects[:,0].mean()),'control_mean':float(effects[:,1].mean()),
            'median_dose_ratio':float(np.median([r['control_dose']/r['target_dose'] for pair in matched for r in pair])),
            'median_control_direction_cosine':float(np.median([r['control_direction_cosine'] for pair in matched for r in pair])),
            'joint_minus_sum':float(interaction.mean()),'interaction_ci95':readout.ci(interaction),
            'passed':bool(exact and len(effects)>=.75*(len(rows)//2) and advantage.mean()>=MIN_EFFECT and interval[0]>0)}


def collect():
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease

    path, work = Path(os.environ['AI2050_TEST_QUESTIONS']), Path(os.environ['AI2050_TEST_WORK_DIR'])
    plan, preflight, review = (json.loads((path.parent/name).read_bytes()) for name in ('protocol.json','preflight.json','review.json'))
    settings = plan['analysis']['selection']
    if (review.get('archive_state')!='pending' or not review.get('server_run_id')
            or not preflight.get('preflight_id') or preflight.get('plan_sha256')!=digest(plan)
            or file_sha(path)!=plan['dataset']['questions_file_sha256'] or settings['source_files']!=source_hashes()):
        raise ValueError('missing verified archive gate or frozen material')
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    for pair in batched(rows,2):
        readout.validate_pair(pair)
    run = review['server_run_id']
    readout.checked_model_snapshot()
    result = {'run_id':run,'behavior':{},'causal':{},'candidate':settings['candidate']}
    cases, artifacts = [], []
    with GpuLease():
        model = Engine()
        model.model.requires_grad_(False)
        try:
            for split in FRAMES:
                started = time.monotonic()
                subset = [r for r in rows if r['split']==split]
                baseline = readout.prefill(model,subset,started,capture=False)
                scored = [r for p in baseline for r in readout.score(p['rows'],p['baseline'],model.tok,run)]
                del baseline
                result['behavior'][split] = readout.gate(scored)
                if not result['behavior'][split]['passed']:
                    cases.extend(scored)
                    result['state']='behavior_stopped:'+split
                    break
                edits, vals = [], []
                for chunk in batched(subset,32):
                    panels = readout.prefill(model,chunk,started)
                    effects, values = causal_batch(model,panels,settings,started)
                    edits.extend(effects)
                    vals.append(values)
                    del panels
                result['causal'][split] = evaluate(edits)
                cases.extend({**a,**b} for a,b in zip(scored,edits,strict=True))
                file = f'native-{split}.npz'
                np.savez(work/file, case_ids=np.array([r['case_id'] for r in subset]),
                         activation=np.concatenate(vals), variants=np.array(['clean','first','last','joint','control','restore']))
                artifacts.append({'path':file,'role':'native_field','retention':'important'})
                print(json.dumps({'split':split,'result':result['causal'][split]},ensure_ascii=False),flush=True)
        finally:
            model.close()
    result.setdefault('state','causal_supported' if all(result['causal'].get(s,{}).get('passed') for s in FRAMES) else 'causal_unresolved')
    result['scope'] = 'B36 query MLP donor substitution, equal-norm rotated residual control and same-site native restoration'
    readout.jsonl(work/'case_results.jsonl',cases)
    save(work/'conclusion.json',result)
    save(work/'artifacts.json',{'schema':'research_test_files.v1','files':artifacts})
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    if sys.argv[1]=='prepare':
        prepare(Path(sys.argv[2]),Path(sys.argv[3]))
    elif sys.argv[1]=='collect':
        collect()
    else:
        raise SystemExit('expected prepare or collect')
