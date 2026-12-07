"""Verify the stable first-token objective on the original white calibration cases."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

import numpy as np

from green_source_shape_technical import (
    CENTER, MDL, TOKEN_FILE, Center, Client, GpuLease, assert_closed, bounded_engine,
    checked_dir, digest, file_sha, parent_receipt, read, readback, save, snapshot, validate_plan,
)
import white_source_shape_field_calibration as legacy
from white_source_shape_field_preflight import OUT as PREFLIGHT, lines
from white_source_shape_numeric_audit import OUT as AUDIT


OUT = PREFLIGHT.parent/'white_source_shape_field_calibration_v2'
SCRIPT = Path(__file__)
METHOD = 'qwen14-white-source-shape-field-calibration.v2'
RUN = 'qwen14-white-source-shape-field-calibration-v2'
LIMIT = 240
RULE = {
    'objective': 'Use the same actual BF16 next-token logits. Cast logits to FP64, subtract the fixed winning logit, exclude it from the alternative sum, and evaluate -log1p(sum exp(relative logits)) before tracing back through the native model.',
    'calibration': 'Same native four-arm 16 prompts, same actual first token and geometry, G/U/A and residual exactly equal to v1. Recompute all 40 blocks/two objectives/three sites; all gradients finite. Local FD compares original native baseline and FP64 smooth readout over the original weights at B39.',
    'gate': 'Reuse v1 32/32 strict direction and <= max(.20,.25*abs(FD)) error for the two strongest incoming B39 units per case (one per objective, epsilon .125). Additionally check all 16 original v1 first-objective units with the same threshold. No exclusion of nearly zero, archived adverse cases, or shape controls. The white-gray objective and its v1 checker remain unchanged.',
    'budget_seconds': LIMIT,
    'scope': 'Technical cases opened previously. Previous V1 is a recorded failure. This v2 stage is not a causal or held-out test.',
}


def first_score(z, first):
    import torch

    logits = z.double()
    relative = logits-logits.gather(1,first[:,None])
    alternatives = relative.scatter(1,first[:,None],-torch.inf)
    return -torch.log1p(torch.exp(alternatives.logsumexp(-1)))


def stable_check(engine, layer, y, da, first, old_units):
    t = engine.t
    scores = da[:, -1].detach().float()
    top = scores.abs().argmax(-1)
    old = t.tensor(old_units,device=y.device)
    units = t.cat((top,old))
    case = t.arange(len(scores),device=y.device).repeat(2)
    gradient = scores[case,units]
    d = layer.mlp.down_proj.weight[:,units].T.double()
    center = y[case,-1].detach().double()
    epsilon = .125
    residual = t.stack((center+epsilon*d,center-epsilon*d))
    norm = engine.decoder.norm
    h = norm.weight.double()*residual*(residual.square().mean(-1,keepdim=True)+norm.variance_epsilon).rsqrt()
    weight = engine.model.lm_head.weight
    fixed = first[case]
    own = (h*weight[fixed].double()).sum(-1)
    mass = t.zeros_like(own)
    start = 0
    for part in weight.split(16384):
        relative = h@part.double().T-own[:,:,None]
        contained = (fixed>=start)&(fixed<start+len(part))
        relative[:,contained,fixed[contained]-start] = -t.inf
        mass += relative.exp().sum(-1)
        start += len(part)
    delta = -t.log1p(mass)
    finite_diff = (delta[0]-delta[1])/(2*epsilon)
    outcomes = [{'unit':u,'gradient':g,'fd':f,'passed':g*f>0 and abs(g-f)<=max(.20,.25*abs(f))}
                for u,g,f in zip(units.tolist(),gradient.tolist(),finite_diff.tolist())]
    count = len(scores)
    return [a | {'fixed_old_unit':b} for a,b in zip(outcomes[:count],outcomes[count:])]


def prepare(archive):
    if archive.request(f'/runs?method={METHOD}&limit=1')['total']:
        raise ValueError('Use the existing v2 registration')
    pilot = parent_receipt(archive,legacy.OUT,('questions.jsonl','case_results.json','conclusion.json','protocol.json','native-00.npz'))
    reference = parent_receipt(archive,AUDIT,('case_results.json','conclusion.json','protocol.json'))
    if any(p['status']!='current_center_verified' for p in (pilot,reference)) or not read(AUDIT/'conclusion.json')['passed']:
        raise ValueError('The FP64 reference or baseline pilot does not verify')
    plan = read(legacy.OUT/'protocol.json')
    acquisition = plan['acquisition']
    if snapshot(MDL)!=acquisition['model_snapshot'] or file_sha(MDL/'tokenizer.json')!=acquisition['tokenizer_sha256']:
        raise ValueError('Local model identity differs')
    original = read(legacy.OUT/'case_results.json')
    fixed = {row['case_id']:row['finite_difference'][0]['unit'] for row in original}
    contract = read(PREFLIGHT/'frozen-contract.json')
    code = file_sha(SCRIPT)
    question_sha = file_sha(legacy.OUT/'questions.jsonl')
    permit = {'authorization':legacy.DELEGATION,'permission':'private local GPU calibration once',
              'contract_sha256':digest(contract),'question_sha256':question_sha,'budget_seconds':LIMIT,
              'stable_rule_sha256':digest(RULE),'source_sha256':code,'capture_sha256':file_sha(Path(legacy.__file__)),
              'run_id':RUN,'parents':[pilot,reference],'fixed_old_units':fixed}
    save(OUT/'run-permit.json',permit)
    save(OUT/'centre-search.json',{'exact_method_matches':0,'parents':[pilot,reference]})
    shutil.copyfile(legacy.OUT/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    shutil.copyfile(legacy.__file__,OUT/'white_source_shape_capture_helper.py')
    plan.update(title='白色同题双归因的原生稳定首词技术核验 v2',
                objective='检验以相对 logit 计算首词概率能否在所有原技术题复核达标。',
                principle='同题原生 BF16，稳定首词目标与独立局部 FP64 差分，原命中和反例全部保留。',
                hypothesis='消除接近数相减后，原生首词梯度和白灰梯度都稳定复算。',
                alternatives='原生 BF16 反向仍可能在近零方向错符或产生不可复算的误差。',
                criteria=RULE['gate'],entrypoint_sha256=code,execution_args=['worker'])
    plan['dataset'] |= {'revision':'v2-same-open-panel','exposure':'Exactly 16 previous pilot cases; no independent holdout'}
    plan['acquisition'] |= {'code_sha256':code,'entrypoint_sha256':code,'questions_file_sha256':question_sha,
                            'capture':acquisition['capture'] | {'boundary':'Same BF16 forward; v2 stable first logp gradient. Positional G/U/A and residual byte-compared to v1.'}}
    plan['analysis'] = {'method_version':METHOD,'code_sha256':code,'scoring_sha256':digest(RULE),
                        'selection':{'rules':RULE,'permit':permit},
                        'required_artifact_roles':['questions','case_results','results','protocol','script','log','reproducibility','native_field']}
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    check = archive.preflight(plan)
    save(OUT/'preflight.json',check)
    registration = archive.start(check,RUN,'recapture','复用原技术批，前向与全部题不变，只以已审计稳定首词表达重做双归因。',pilot['run_id'])
    if registration['plan_sha'] != digest(plan):
        raise ValueError('Registration refers to different inputs')
    save(OUT/'registration.json',registration)


def worker():
    start = monotonic()
    print('White v2 technical 0/40. Starting native BF16.',flush=True)
    import torch as t

    sys.path.insert(0,str(SCRIPT.resolve().parents[1]/'glm5'))
    from kv_bf_q14 import Engine
    from long_color_binding import progress

    permit = read(OUT/'run-permit.json')
    contract = read(PREFLIGHT/'frozen-contract.json')
    if (not (OUT/'registration.json').is_file() or permit['source_sha256']!=file_sha(SCRIPT) or
        permit['capture_sha256']!=file_sha(Path(legacy.__file__)) or permit['contract_sha256']!=digest(contract) or
        permit['question_sha256']!=file_sha(OUT/'questions.jsonl') or permit['stable_rule_sha256']!=digest(RULE)):
        raise ValueError('v2 worker inputs are outside the registered permit')
    if not t.cuda.is_available() or not t.cuda.is_bf16_supported():
        raise RuntimeError('Native CUDA BF16 unavailable')
    rows = lines(OUT/'questions.jsonl')
    ids = [row['case_id'] for row in rows]
    fixed = [permit['fixed_old_units'][i] for i in ids]

    def checker(engine,layer,y,da,objective,first,palette):
        if objective == 0:
            return stable_check(engine,layer,y,da,first,fixed)
        return legacy.numerical_check(engine,layer,y,da,objective,first,palette)

    with GpuLease():
        model = bounded_engine(Engine)()
        try:
            model.model.requires_grad_(False)
            details, status, fields = legacy.capture(model,rows,contract,progress,start,first_score=first_score,local_check=checker)
            save(OUT/'case_results.json',details)
            numerics = [row['finite_difference'] for row in details if 'finite_difference' in row]
            dynamic_count = sum(bool(v['passed']) for group in numerics for v in group)
            old_count = sum(bool(group[0]['fixed_old_unit']['passed']) for group in numerics)
            bits_exact = False
            if fields is not None:
                with np.load(legacy.OUT/'native-00.npz',allow_pickle=False) as old:
                    bits_exact = old['ids'].tolist()==ids and all(np.array_equal(old[k],fields[k]) for k in ('g','u','a','residual'))
                np.savez_compressed(OUT/'native-attribution-v2.npz',ids=ids,
                                    attribution=fields['attribution'],objectives=fields['objectives'])
            final = status | {'passed':status['layers']==40 and bits_exact and dynamic_count==32 and old_count==16,
                'rows':len(rows),'dynamic_fd_passes':dynamic_count,'original_units_passes':old_count,
                'native_value_identity_v1':bits_exact,'elapsed_seconds':round(monotonic()-start,2)}
            save(OUT/'conclusion.json',final)
        finally:
            model.close()


def execute():
    checked_dir(OUT,2*2**30,operation='白色稳定首词 v2 技术核验')
    archive,center = Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').is_file():
        prepare(archive)
    log = OUT/'worker.log'
    conclusion = OUT/'conclusion.json'
    if log.exists() and not conclusion.exists():
        raise ValueError('Earlier v2 run unresolved; inspect the existing worker log')
    if not log.exists():
        with log.open('x',encoding='utf-8') as stream:
            try:
                result = subprocess.run([sys.executable,'-B','-u','-X','utf8',str(SCRIPT),'worker'],
                      stdout=stream,stderr=subprocess.STDOUT,timeout=LIMIT,check=False).returncode
            except subprocess.TimeoutExpired:
                result = 'timeout'
        if not conclusion.exists():
            save(conclusion,{'passed':False,'failure':result})
    if not (OUT/'case_results.json').exists():
        save(OUT/'case_results.json',{'missing':'No complete native rows. Raw worker log retained.'})
    files = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results',
             'protocol.json':'protocol',SCRIPT.name:'script','worker.log':'log'}
    files.update(dict.fromkeys(('white_source_shape_capture_helper.py','preflight.json','registration.json','centre-search.json','run-permit.json'),'reproducibility'))
    if (OUT/'native-attribution-v2.npz').exists() and read(conclusion).get('layers')==40:
        files['native-attribution-v2.npz'] = 'native_field'
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':r,'retention':'core'} for n,r in files.items()]})
    receipt_path = OUT/'server-receipt.json'
    receipt = read(receipt_path) if receipt_path.exists() else archive.submit(
        RUN,manifest,'completed' if read(conclusion)['passed'] else 'failed','稳定首词 v2 技术批与所有旧单位控制。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print(read(conclusion),flush=True)
    print('Private readback',receipt['receipt_sha256'],flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('worker','execute'))
    if p.parse_args().stage == 'worker':
        worker()
    else:
        execute()


if __name__ == '__main__':
    main()
