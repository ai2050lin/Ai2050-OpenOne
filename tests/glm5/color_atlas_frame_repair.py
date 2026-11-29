"""Reconfirm a frozen gradient map under one preregistered answer-format repair."""

from itertools import batched
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent/'deploy/storage_policy.json').is_file())
SCRIPT = ROOT/'tests/glm5/color_atlas_frame_repair.py'
sys.path[:0] = [str(ROOT), str(SCRIPT.parent)]

import color_atlas_gradient as base
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan


OUT = ROOT/'tests/glm5/result/color_atlas_frame_repair_14b_v1'
SEED = 31053683
SPLITS = {'pilot':16,'heldout_frame':64}
SUFFIX = '只写颜色，不写说明。'


def repair_frame(tokenizer, row, assigned):
    content = row['input']+'\n'+SUFFIX
    prompt = tokenizer.apply_chat_template([{'role':'user','content':content}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    records = {f'record{i}':f"工单核验［{row['labels'][i]}］，外壳标记为「{color}」。" for i,color in enumerate(assigned)}
    positions = base.spans(encoded['offset_mapping'],prompt,records)
    slots = []
    for literal,color in zip(records.values(),assigned,strict=True):
        start = prompt.index(literal)+literal.index(color)
        slots.append(next(i for i,(a,b) in enumerate(encoded['offset_mapping']) if a<=start<b))
    row.update(input=content,prompt=prompt,token={'ids':encoded['input_ids'],'slots':slots,
                                                 'regions':positions,'read':len(encoded['input_ids'])-1})


def material(tokenizer):
    choices = {}
    for color in base.COLORS:
        forms = [tokenizer.encode(token,add_special_tokens=False) for token in (color,color+'色')]
        if any(len(ids)!=1 for ids in forms):
            raise ValueError('frozen single-token forms unavailable')
        choices[color] = [ids[0] for ids in forms]
    result = []
    for step,(split,count) in enumerate(SPLITS.items()):
        for i in range(count):
            code = 810000+10000*step+i
            notes = random.Random(SEED+code).sample(base.NOTES,len(base.NOTES))
            target,early,length = i%2,(i//2)%2==0,('standard','extended')[(i//4)%2]
            family = f'cfr-{split}-{i:03d}'
            pair = []
            for arm in range(2):
                assigned = base.COLORS if arm==0 else base.COLORS[::-1]
                row = base.prompt_for(tokenizer,code,target,assigned,notes,length,'dispatch',early)
                base.new_frame(tokenizer,row,assigned,target)
                repair_frame(tokenizer,row,assigned)
                if not 480<=len(row['token']['ids'])<=base.PAD_WIDTH:
                    raise ValueError(f'token budget {family}')
                row.update(case_id=f'{family}-{arm}',family_id=family,split=split,expected=assigned[target],
                           length=length,early=early,choices=choices,target=target,arm=arm)
                pair.append(row)
            base.validate_pair(pair)
            result.extend(pair)
    return result


def sources():
    return base.sources() | {SCRIPT.relative_to(ROOT).as_posix():file_sha(SCRIPT)}


def prepare(source):
    from transformers import AutoTokenizer

    checked_dir(OUT,2**30,operation='修正句式与原生梯度输出预算')
    report = json.loads((source/'conclusion.json').read_bytes())
    frozen = json.loads((source/'candidate.json').read_bytes())
    if report['state']!='behavior_stopped:heldout_frame' or not report['prediction']['confirm']['mlp']['passed']:
        raise ValueError('this repair requires an existing passing MLP entity panel and failed frame behavior')
    plan = json.loads((source/'protocol.json').read_bytes())
    if frozen['plan_sha256']!=digest(plan) or report['candidate']!=frozen['candidate']:
        raise ValueError('frozen source candidate or baseline mismatch')
    tokenizer = AutoTokenizer.from_pretrained(base.MODEL,local_files_only=True)
    rows = material(tokenizer)
    qpath = OUT/'questions.jsonl'
    base.jsonl(qpath,rows)
    qsha, code = file_sha(qpath), sources()
    proof = {'parent_run':report['run_id'],'parent_result_sha256':file_sha(source/'conclusion.json'),
             'candidate_sha256':file_sha(source/'candidate.json'),'candidate':frozen['candidate'],
             'baseline':frozen['baseline'],'inherited_confirm':report['prediction']['confirm'],
             'code':code,'suffix':SUFFIX,'groups':SPLITS}
    plan.update(title='颜色绑定的新句式复测：补回答案格式并检验冻结归因',
                objective='保留失败的新句式，只加回原有的颜色格式要求，检验跨句式归因是否过门。',
                principle='先在试跑校准答色行为，随后在独立家族仅验证已有冻结候选和基线；旧头结论仍受跨家族失败限制。',
                hypothesis='新句式恢复明确颜色输出后，B36 组能在独立材料预测供体置换效应。',
                alternatives='输出格式先验、句式变化、剂量代理和非线性共同作用。',
                criteria='固定原行为门、0.20数值门和2%留出预测门。继承的确认指标单列出处；旧材料仅用于回归。试跑及留出分别记录，任何前置门失败即停。')
    plan['dataset']={'id':'long-color-binding-14b-grad-donor-format-repair','revision':'1','case_count':len(rows),
                     'content_sha256':qsha,'questions_file_sha256':qsha,
                     'split_manifest_sha256':digest([(r['family_id'],r['split']) for r in rows]),
                     'exposure':'new families, frozen suffix, no discovery re-selection'}
    plan['entrypoint_sha256']=file_sha(SCRIPT)
    plan['acquisition'].update(entrypoint_sha256=file_sha(SCRIPT),code_sha256=digest(code),
         environment_sha256=digest(runtime_identity()),questions_file_sha256=qsha,seed=SEED,
         inputs_sha256=digest([r['token']['ids'] for r in rows]))
    plan['analysis'].update(method_version='color-atlas-grad-donor.frame-repair.v1',selection=proof,
                            code_sha256=digest(code),scoring_sha256=digest(proof))
    validate_plan(plan)
    save(OUT/'plan.json',plan)
    print(json.dumps({'views':len(rows),'plan_sha256':digest(plan),'prior':report['run_id']},ensure_ascii=False),flush=True)


def collect():
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease

    path, work = Path(os.environ['AI2050_TEST_QUESTIONS']), Path(os.environ['AI2050_TEST_WORK_DIR'])
    plan, pf, review = (json.loads((path.parent/name).read_bytes()) for name in ('protocol.json','preflight.json','review.json'))
    proof = plan['analysis']['selection']
    if (review.get('archive_state')!='pending' or not review.get('server_run_id') or not pf.get('preflight_id')
            or pf.get('plan_sha256')!=digest(plan) or file_sha(path)!=plan['dataset']['questions_file_sha256']
            or sources()!=proof['code']):
        raise ValueError('official preflight and frozen identities required')
    run_id = review['server_run_id']
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    for pair in batched(rows,2):
        base.validate_pair(pair)
    candidate = proof['candidate']
    result = {'run_id':run_id,'parent_run':proof['parent_run'],'candidate':candidate,'behavior':{},'numeric':{},
              'prediction':{'confirm':proof['inherited_confirm']},'inherited_splits':['confirm']}
    score_rows, files = [], []
    base.checked_model_snapshot()
    with GpuLease():
        model = Engine()
        model.model.requires_grad_(False)
        try:
            for split in SPLITS:
                subset = [r for r in rows if r['split']==split]
                started = time.monotonic()
                forward = base.prefill(model,subset,started,capture=False)
                scored = [row for p in forward for row in base.score(p['rows'],p['baseline'],model.tok,run_id)]
                del forward
                result['behavior'][split]=base.gate(scored)
                score_rows.extend(scored)
                if not result['behavior'][split]['passed']:
                    result['state']='behavior_stopped:'+split
                    break
                if split=='pilot':
                    print(json.dumps({'stage':'pilot','behavior':result['behavior'][split]},ensure_ascii=False),flush=True)
                    continue
                measurements, native = [], {}
                error,same=0.,True
                for offset in range(0,len(subset),32):
                    panels=base.prefill(model,subset[offset:offset+32],started)
                    _,functional=base.inspect_panels(model,panels,started,candidate)
                    value, first = [np.concatenate([p[i] for p in functional[0]]) for i in (0,1)]
                    error=max(error,max(abs(float(r['red_minus_blue'])-float(m)) for r,m in zip(scored[offset:offset+len(value)],value,strict=True)))
                    same=same and all(r['actual_token_id']==token for r,token in zip(scored[offset:offset+len(first)],first,strict=True))
                    measurements.extend(base.measures(panels,candidate,functional))
                    for kind in ('head','mlp'):
                        for col,field in enumerate(('activation','gradient')):
                            native.setdefault(kind+'_'+field,[]).extend(p['native'][kind][col] for p in panels)
                    del panels
                    print(json.dumps({'stage':split,'completed':offset+len(value),'total':len(subset),'max_margin_error':error}),flush=True)
                result['numeric'][split]={'max_margin_error':error,'top1_identical':same}
                np.savez(work/'attribution-heldout_frame.npz',case_ids=np.array([r['case_id'] for r in subset]),
                         **{k:np.concatenate(v) for k,v in native.items()})
                files.append({'path':'attribution-heldout_frame.npz','role':'native_field','retention':'important'})
                base.jsonl(work/'substitutions.jsonl',measurements)
                files.append({'path':'substitutions.jsonl','role':'derived','retention':'important'})
                if error>base.MAX_REPLAY_ERROR or not same:
                    result['state']='numeric_stopped:'+split
                else:
                    result['prediction'][split]=base.predict_gate(measurements,proof['baseline'])
                    passed={kind:all(result['prediction'][s][kind]['passed'] for s in ('confirm',split)) for kind in ('head','mlp')}
                    result['passed_components']=passed
                    result['state']='prediction_passed' if any(passed.values()) else 'prediction_stopped'
        finally:
            model.close()
    result['unverified']=['source-token edges','matched multi-edge ablation','native receiver restoration','VPD','other colors']
    base.jsonl(work/'case_results.jsonl',score_rows)
    save(work/'candidate.json',{'candidate':candidate,'parent_run':proof['parent_run'],'candidate_sha256':proof['candidate_sha256']})
    files.append({'path':'candidate.json','role':'reproducibility','retention':'important'})
    save(work/'artifacts.json',{'schema':'research_test_files.v1','files':files})
    save(work/'conclusion.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare(Path(sys.argv[2]))
    elif sys.argv[1]=='collect':
        collect()
    else:
        raise SystemExit('expected prepare or collect')
