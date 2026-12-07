"""Recompute the two B39 directional derivatives with the frozen CPU FP64 reference."""

from collections import Counter
from pathlib import Path
import shutil
from time import monotonic
from urllib.parse import urlencode

import numpy as np

from c022_bounded_bf16_reader import bf16_range, range_chunks
from green_source_shape_technical import (
    CENTER, MDL, TOKEN_FILE, Center, Client, assert_closed, checked_dir, digest,
    file_sha, parent_receipt, read, readback, save, snapshot, validate_plan,
)
from white_source_shape_field_calibration import OUT as PILOT
from white_source_shape_field_preflight import OUT as PREFLIGHT, lines


OUT = PILOT.parent/'white_source_shape_numeric_audit_v1'
SCRIPT = Path(__file__)
RUN = 'qwen14-white-source-shape-numeric-audit-v1'
METHOD = 'qwen14-white-source-shape-numeric-audit.v1'
WEIGHTS = {'norm':'model.norm.weight','down':'model.layers.39.mlp.down_proj.weight','head':'lm_head.weight'}
EPS = (.0625,.125,.25)
RULE = {'dtype':'FP64 local derivative and fixed-step finite differences; BF16 source bits preserved.',
        'epsilon':list(EPS),'absolute_tolerance':1e-11,'relative_tolerance':.01,
        'subtraction_probe':'Compare naive subtraction and stable relative logits on the same FP64-projected logits rounded to FP32. This isolates subtraction and summation effects; it does not reproduce the GPU projection kernel.',
        'roundoff_scale':'A 1-ULP step of the FP32 winning logit divided by 2 epsilon (epsilon .125). Treat |FP64 analytic| smaller than that step as below the old FD resolution.',
        'admission':'Require all 32 analytic/central comparisons at all 3 fixed epsilons within tolerance for a validated CPU reference. Preserve old numerical failures and native BF16 signs, including zero or divergent directions; do not promote v1.',
        'counterexamples':'Same 16 original open cases, exact previously chosen units, two frozen objectives, no new forwards.'}


def log(message):
    print(message,flush=True)
    with (OUT/'runtime.log').open('a',encoding='utf-8') as stream:
        print(message,file=stream,flush=True)


def model_files():
    index = read(MDL/'model.safetensors.index.json')['weight_map']
    return {kind: (MDL/index[name],name) for kind,name in WEIGHTS.items()}


def f64(data):
    return (np.asarray(data,dtype=np.uint32)<<16).view(np.float32).astype(np.float64)


def rows_from_weight(spec, indices):
    path,name = spec
    shape,offset = bf16_range(path,name)
    stride = int(np.prod(shape[1:]))*2
    view = np.empty((len(indices),stride//2),dtype=np.float64)
    for i,idx in enumerate(indices):
        if not 0 <= idx < shape[0]:
            raise ValueError('Weight row outside the verified tensor')
        chunk, = range_chunks(path,offset+idx*stride,stride,buffer_bytes=stride)
        view[i] = f64(np.frombuffer(chunk,dtype='<u2'))
    return view


def selected_columns(spec, indices):
    path,name = spec
    (d,units),offset = bf16_range(path,name)
    cols = np.empty((d,len(indices)),dtype=np.float64)
    rows_per_chunk = (8*2**20)//(units*2)
    n = 0
    for chunk in range_chunks(path,offset,d*units*2,buffer_bytes=rows_per_chunk*units*2):
        bits = np.frombuffer(chunk,dtype='<u2').reshape(-1,units)
        cols[n:n+len(bits)] = f64(bits[:,indices])
        n += len(bits)
    if n != d:
        raise ValueError('Incomplete down-projection tensor')
    return cols.T


def rmsnorm(states, weight, epsilon):
    scale = np.sqrt(np.mean(states**2,axis=-1,keepdims=True)+epsilon)
    return weight*states/scale


def state_directions(base, directions, weight, epsilon):
    # The readout score is evaluated at the actual BF16 residual and its local perturbations.
    states = np.vstack([base]+[base+s*e*directions for e in EPS for s in (1.,-1.)])
    hidden = rmsnorm(states,weight,epsilon)
    scale = np.sqrt(np.mean(base**2,axis=-1,keepdims=True)+epsilon)
    tangent = weight*(directions/scale-base*np.mean(base*directions,axis=-1,keepdims=True)/scale**3)
    return hidden,tangent


def score_logp(head_spec, hidden, tangent, winners):
    path,name = head_spec
    (vocab,width),offset = bf16_range(path,name)
    n = len(winners)
    chosen = rows_from_weight(head_spec,winners)
    own = np.einsum('knd,nd->kn',hidden.reshape(-1,n,width),chosen).reshape(-1)
    own_derivative = np.einsum('nd,nd->n',tangent,chosen)
    tiled_winners = np.tile(winners,len(hidden)//n)
    mass = np.zeros(len(hidden),dtype=np.float64)
    numerator = np.zeros(n,dtype=np.float64)
    naive_lse = np.full(len(hidden),-np.inf,dtype=np.float32)
    max_alternative = np.full(n,-np.inf,dtype=np.float64)
    row_start = 0
    start = monotonic()
    part_rows = (16*2**20)//(width*2)
    for chunk in range_chunks(path,offset,vocab*width*2,buffer_bytes=part_rows*width*2):
        raw = f64(np.frombuffer(chunk,dtype='<u2')).reshape(-1,width)
        row_end = row_start+len(raw)
        logits = hidden@raw.T
        native_float = logits.astype(np.float32)
        inside = (tiled_winners>=row_start)&(tiled_winners<row_end)
        if inside.any():
            native_float[inside,tiled_winners[inside]-row_start] = own[inside].astype(np.float32)
        peak = native_float.max(axis=1)
        local_lse = peak+np.log(np.exp(native_float-peak[:,None]).sum(axis=1,dtype=np.float32))
        naive_lse = np.logaddexp(naive_lse,local_lse)
        relative = logits-own[:,None]
        relative[inside,tiled_winners[inside]-row_start] = -np.inf
        max_alternative = np.maximum(max_alternative,relative[:n].max(axis=1))
        if np.any(relative > 700):
            raise ValueError('Frozen winner is not a stable reference for the replay vocabulary')
        rates = np.exp(relative)
        mass += rates.sum(axis=1)
        relative_tangent = tangent@raw.T-own_derivative[:,None]
        numerator += np.einsum('nm,nm->n',rates[:n],relative_tangent)
        row_start = row_end
        if row_start==vocab or (row_start//part_rows)%16==0:
            elapsed = monotonic()-start
            log(f'Vocabulary {row_start}/{vocab}; elapsed {elapsed:.1f}s; ETA {elapsed*(vocab-row_start)/row_start:.1f}s.')
    if row_start != vocab:
        raise ValueError('Incomplete vocabulary tensor')
    naive = own.astype(np.float32)-naive_lse
    return -np.log1p(mass).reshape(-1,n), -numerator/(1+mass[:n]), naive.reshape(-1,n), own[:n], max_alternative


def score_margin(head_spec, hidden, tangent, palette):
    n = len(tangent)
    logits = []
    derivatives = []
    for color in ('white','gray'):
        weight = rows_from_weight(head_spec,palette[color])
        z = hidden@weight.T
        peak = z.max(axis=1,keepdims=True)
        terms = np.exp(z-peak)
        total = terms.sum(axis=1)
        logits.append((peak[:,0]+np.log(total)).reshape(-1,n))
        derivatives.append(np.sum((terms[:n]/total[:n,None])*(tangent@weight.T),axis=1))
    return logits[0]-logits[1],derivatives[0]-derivatives[1]


def prepare(archive):
    queries = {}
    for field,term in (('method',METHOD),('q','高置信首词'),('q','白色'),('q','双归因技术核验')):
        page = archive.request('/runs?'+urlencode({field:term,'limit':100}))
        if page['total'] != len(page['items']):
            raise ValueError('Truncated center search')
        queries[term] = [item['id'] for item in page['items']]
    if queries[METHOD]:
        raise ValueError('Exact audit already registered')
    parent = parent_receipt(archive,PILOT,('questions.jsonl','protocol.json','conclusion.json','native-00.npz','case_results.json'))
    frozen = parent_receipt(archive,PREFLIGHT,('frozen-contract.json',))
    if parent['status'] != 'current_center_verified' or frozen['status'] != 'current_center_verified':
        raise ValueError('Same-root audited parent required')
    record = read(PILOT/'conclusion.json')
    if record['passed'] or record['finite_difference_total'] != 32:
        raise ValueError('Expected the unpromoted 16-case calibration')
    plan = read(PILOT/'protocol.json')
    if snapshot(MDL) != plan['acquisition']['model_snapshot']:
        raise ValueError('Wrong local model snapshot')
    assets = model_files()
    selection = {'parents':[parent,frozen],'rule':RULE,
                 'tensor_ranges':{k:{'shard':s[0].name,'tensor':s[1],'range':bf16_range(*s)} for k,s in assets.items()}}
    plan.update(title='白色技术批 B39 首词饱和与 FP32 相减误差复算',
                objective='原地复算两目标 32 个局部导数，区分差分舍入与原生梯度的精度边界。',
                principle='相对 winner logit 的稳定 FP64 公式，独立解析梯度和固定三步长中心差分。',
                hypothesis='六个原首词失败位落入旧差分舍入噪声范围，且稳定参考可区分接近零的信号。',
                alternatives='BF16 梯度方向也漂移，CPU 投影精度或模板条件改变了梯度。',
                criteria=RULE['admission'])
    plan['analysis'] = {'method_version':METHOD,'code_sha256':file_sha(SCRIPT),
            'scoring_sha256':digest(selection),'selection':selection,
            'required_artifact_roles':['questions','case_results','results','protocol','script','log','reproducibility']}
    validate_plan(plan)
    check = archive.preflight(plan)
    if not any(row['run_id']==parent['run_id'] and 'same_acquisition_key' in row['reasons'] for row in check['matches']):
        raise ValueError('No matching acquisition lineage')
    save(OUT/'protocol.json',plan)
    save(OUT/'centre-search.json',{'queries':queries,'parents':[parent,frozen]})
    save(OUT/'preflight.json',check)
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    shutil.copyfile(PILOT/'questions.jsonl',OUT/'questions.jsonl')
    reg = archive.start(check,RUN,'analysis_only','复用失败技术批及同一模型终端原值，高精度复算数值误差，不开 GPU。',parent['run_id'])
    if reg['plan_sha'] != digest(plan):
        raise ValueError('Registration digest differs')
    save(OUT/'registration.json',reg)


def audit():
    questions = lines(OUT/'questions.jsonl')
    cases = read(PILOT/'case_results.json')
    ids = [row['case_id'] for row in questions]
    assets = model_files()
    epsilon = read(MDL/'config.json')['rms_norm_eps']
    with np.load(PILOT/'native-00.npz',allow_pickle=False) as f:
        if f['ids'].tolist() != ids or [row['case_id'] for row in cases] != ids:
            raise ValueError('Pilot case identity differs')
        base = f64(f['residual'][:,-1,-1])
        old = f['objectives']
    winners = np.array([r['first'] for r in cases],dtype=np.int64)
    norm_spec = assets['norm']
    (width,),offset = bf16_range(*norm_spec)
    chunk, = range_chunks(norm_spec[0],offset,width*2,buffer_bytes=width*2)
    norm = f64(np.frombuffer(chunk,dtype='<u2'))
    flat_units = [r['finite_difference'][i]['unit'] for i in range(2) for r in cases]
    directions = selected_columns(assets['down'],flat_units).reshape(2,len(ids),width)
    log('B39 source tensors reconstructed on CPU; starting streaming vocabulary comparison.')
    hidden,tangent = state_directions(base,directions[0],norm,epsilon)
    logp,lp_analytic,naive,winning_logit,max_alternative = score_logp(assets['head'],hidden,tangent,winners)
    hidden,tangent = state_directions(base,directions[1],norm,epsilon)
    margin,margin_analytic = score_margin(assets['head'],hidden,tangent,read(PREFLIGHT/'frozen-contract.json')['palette'])
    source = [('actual_first_logp',logp,lp_analytic),('white_gray_margin',margin,margin_analytic)]
    counts = Counter()
    details = []
    for n,q in enumerate(questions):
        for k,(label,values,analytic) in enumerate(source):
            slope = float(analytic[n])
            fd = [(float(values[1+2*j,n])-float(values[2+2*j,n]))/(2*e) for j,e in enumerate(EPS)]
            agreement = max(abs(slope-v) for v in fd) <= max(RULE['absolute_tolerance'],RULE['relative_tolerance']*abs(slope))
            previous = cases[n]['finite_difference'][k]
            same_sign = np.sign(slope)==np.sign(previous['gradient'])
            counts['reference_agreement'] += agreement
            counts[label+'_native_sign'] += bool(same_sign)
            counts[label+'_reference_agreement'] += agreement
            stability = {'stable_base':float(values[0,n]),'stable_analytic_slope':slope,'stable_fd_by_epsilon':fd,
                         'reference_agreement':bool(agreement),'previous_native_sign_agrees':bool(same_sign)}
            if k == 0:
                ulp = abs(float(np.spacing(np.float32(winning_logit[n]))))/(2*EPS[1])
                below = abs(slope) < ulp
                counts['old_failed_rows_below_one_ulp'] += bool(not previous['passed'] and below)
                counts['old_failed_rows_native_sign_agrees'] += bool(not previous['passed'] and same_sign)
                stability |= {'same_logits_fp32_naive_base':float(naive[0,n]),
                              'same_logits_fp32_naive_fd':float((naive[3,n]-naive[4,n])/(2*EPS[1])),
                              'fp32_one_ulp_slope':ulp,'below_one_ulp_slope':below,
                              'max_other_logit_minus_winner':float(max_alternative[n])}
            details.append({'case_id':ids[n],'noun':q['noun'],'frame':q['frame'],'arm':q['arm'],
                            'objective':label,'archived_value':float(old[n,k]),'archived_check':previous} | stability)
    if any(not np.isfinite(values).all() for _,values,_ in source):
        raise ArithmeticError('Non-finite reference score')
    save(OUT/'case_results.json',details)
    save(OUT/'conclusion.json',{'passed':counts['reference_agreement']==32,'rows':len(questions),'objectives':2,
         'counts':dict(counts),'old_passed':False,'confirmed_behavior_or_community':False, 'gpu_seconds':0})
    log(f'Reference check: {counts["reference_agreement"]}/32. GPU time 0 seconds.')


def main():
    checked_dir(OUT,512*2**20,operation='白色首词饱和 CPU 高精度复算')
    archive,center = Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').is_file():
        prepare(archive)
    if not (OUT/'conclusion.json').is_file():
        audit()
    files = {'questions.jsonl':'questions','case_results.json':'case_results','conclusion.json':'results',
             'protocol.json':'protocol',SCRIPT.name:'script','runtime.log':'log'}
    files.update(dict.fromkeys(('preflight.json','registration.json','centre-search.json'),'reproducibility'))
    manifest = OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':r,'retention':'core'} for n,r in files.items()]})
    receipt_path = OUT/'server-receipt.json'
    receipt = read(receipt_path) if receipt_path.is_file() else archive.submit(
        RUN,manifest,'completed','复核高置信首词和白灰词族的局部数值参考，保留原冻结门终态。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print(read(OUT/'conclusion.json'),flush=True)
    print('Private readback',receipt['receipt_sha256'],flush=True)


if __name__ == '__main__':
    main()
