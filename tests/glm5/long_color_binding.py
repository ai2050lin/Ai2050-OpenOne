"""Archive-gated Qwen3-14B pilot for one long-context color-binding mechanism."""

from collections import defaultdict
from itertools import batched
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
sys.path[:0] = [str(ROOT), str(ROOT / 'tests/glm5')]

import numpy as np

from deploy.storage_policy import checked_dir, check_write, staging_file
from deploy.test_archive_client import runtime_identity, save
from long_color_binding_material import COLORS, MIN_TOKENS, SEED, SPLITS, build, validate_pair
from shared.dist_protocol.test_archive import canonical, digest, file_sha, validate_plan


MODEL = ROOT / 'models/hf/Qwen3-14B'
SNAPSHOT = '1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce'
OUT = ROOT / 'tests/glm5/result/long_color_binding_14b_v1'
STORAGE_GIB = 15
BATCH = 4
PAD_WIDTH = 704
SHARD = 96
GATE = .75
EARLY = 20
FEATURES = 32
RIDGE = 8
REPLAY_FAMILIES = 48
SOURCE_RUNS = ['SOURCE-BINDING-TRANSFER-20261113-v1', 'clt_b26_compact_v1',
               'record-9e0fd3dc-274f-4bfb-b411-18094adc30bc',
               'record-35018544-7b1b-4897-a434-906dbea9636c']


def sources():
    from cross_expression_pilot import source_hashes

    return source_hashes() | {f'tests/glm5/{name}':file_sha(ROOT / 'tests/glm5' / name)
                              for name in ('long_color_binding.py', 'long_color_binding_material.py')}


def jsonl(path, rows):
    with staging_file(path) as draft, draft.open('wb') as file:
        for row in rows:
            file.write(canonical(row) + b'\n')


def checked_model_snapshot():
    from shared.dist_protocol.natural_register_runner import snapshot

    if snapshot(MODEL) != SNAPSHOT:
        raise ValueError('Qwen3-14B snapshot differs from frozen native-weight reference')


def material():
    from transformers import AutoTokenizer

    rows = build(AutoTokenizer.from_pretrained(MODEL, local_files_only=True))
    details = {}
    for split in SPLITS:
        members = [r for r in rows if r['split'] == split]
        lengths = [len(r['token']['ids']) for r in members]
        if max(lengths) > PAD_WIDTH:
            raise ValueError(f'{split} has an input beyond the fixed padded width')
        distances = [r['token']['read'] - p for r in members for p in r['token']['slots']]
        details[split] = {'families':len(members)//2, 'views':len(members), 'min_tokens':min(lengths),
                          'max_tokens':max(lengths), 'min_source_distance':min(distances),
                          'separate_family_entities':True, 'frame':members[0]['frame']}
    return rows, details


def prepare():
    checked_dir(OUT, STORAGE_GIB * 2**30, operation='长档案颜色绑定材料和原场预算')
    rows, details = material()
    print(json.dumps({'stage':'material', 'splits':details}, ensure_ascii=False), flush=True)
    print('Verifying original local weights before freezing the plan', flush=True)
    checked_model_snapshot()
    question = OUT / 'questions.jsonl'
    jsonl(question, rows)
    qsha, files = file_sha(question), sources()
    entry = files['tests/glm5/long_color_binding.py']
    settings = {'gate':GATE, 'early_boundary':EARLY, 'features':FEATURES, 'ridge':RIDGE,
                'min_tokens':MIN_TOKENS, 'prediction_min_mse_gain':.02, 'intervention_min_logit':.10,
                'dose_ratio':[.9, 1.1], 'dose_min':.01, 'replay_families_per_split':REPLAY_FAMILIES,
                'head_candidate':'largest family-weighted signed target-minus-foil regional pre-norm output projection divided by native head-Z norm; exclude final block to test later recipients',
                'receiver_candidate':'eight same-layer A coordinates, from a later block within eight blocks, ranked by standardized color-signed activation; blocked-source native A rescue vs a same-size norm-matched random rescue',
                'random':'same count/split, random early coordinates and same-block non-target heads, projected-dose match',
                'power':'256 pairs per test panel for prediction; 48 for diagnostic intervention; conclusions require family-interval and dose coverage, no significance from rows as independent replicates'}
    spec = {
        'schema':'research_test_plan.v1', 'kind':'real',
        'title':'长档案颜色绑定：Qwen3-14B 从两条记录取目标箱色',
        'objective':'仅检验目标箱色怎样在下一 token 预测中受档案位置、注意力写入与下游处理影响。',
        'principle':'同家族只交换红蓝归属。长档案的干扰记录、自然背景、行序与实际非颜色 token 完全固定。',
        'hypothesis':'可冻结的早期状态在两套留出上预测颜色分差。冻结 Head 的目标区域写入阻断和原生恢复能选择性改变或恢复分差，优于匹配同块控制。',
        'alternatives':'绝对位置、嵌入词频、题末取值、残差旁路、单头冗余、供体或剂量所致普遍扰动。',
        'criteria':'各长度×位置格至少 .75 家族双侧正确、成对方向正确和自然首 token 双侧正确。两套留出在输出分差和目标来源质量差两个终点上，对位置文本与等预算随机基线至少有 .02 相对 MSE 降低，家族区间下界大于 0 才进入干预。干预在两留出分开报告：匹配剂量 0.90–1.10，剂量大于 .01，命中家族至少一半。来源改选、去除来源写入和下游原生恢复各自相对控制至少 .10 logit 且 95% 家族区间下界大于零。各阶段未通过则保留反例后停止后续阶段。',
        'domains':['KN'], 'family_ids':['context-color-binding', 'record-lookup', 'long-context-color-binding'],
        'dataset':{'id':'long-color-binding-14b', 'revision':'1', 'content_sha256':qsha,
                   'questions_file_sha256':qsha, 'case_count':len(rows),
                   'exposure':'original authored material; pilot/discovery/confirm/heldout_frame use disjoint inventory codes; no confirmation intervention before candidate freeze',
                   'split_manifest_sha256':digest([(r['case_id'],r['family_id'],r['split'],r['frame']) for r in rows])},
        'acquisition':{'model_id':'Qwen3-14B', 'model_snapshot':SNAPSHOT,
                       'tokenizer_sha256':file_sha(MODEL / 'tokenizer.json'), 'entrypoint_sha256':entry,
                       'questions_file_sha256':qsha, 'inputs_sha256':digest([r['token']['ids'] for r in rows]),
                       'code_sha256':digest(files), 'environment_sha256':digest(runtime_identity()),
                       'precision':'original BF16, FP32 attention diagnostics and score arithmetic', 'seed':SEED,
                       'generation':{'steps':1,'thinking':False,'batch':BATCH,'right_padding_width':PAD_WIDTH,'script_args':['collect']},
                       'capture':{'layers':'all','readouts':['both source color positions','last input token'],
                                  'boundary':'all residual boundaries; all query heads, two regional writes and per-head Q/K/V at answer/source; full query MLP G/U/A, full final logits'}},
        'analysis':{'method_version':'long-color-binding.v1', 'code_sha256':digest(files), 'scoring_sha256':digest(settings),
                    'selection':settings | {'sources':files, 'reuse_references':SOURCE_RUNS, 'split_summary':details},
                    'required_artifact_roles':['questions','protocol','case_results','results','native_field']},
        'entrypoint_sha256':entry, 'execution_args':['collect'],
    }
    validate_plan(spec)
    save(OUT / 'plan.json', spec)
    save(OUT / 'material-audit.json', {'plan_sha256':digest(spec), 'questions_sha256':qsha, 'splits':details,
        'test_scope':'model-free material validation only', 'tokenizer_sha256':spec['acquisition']['tokenizer_sha256'],
        'input_diff':'exactly two source color positions in every pair; token inventories, lengths and readout positions matched',
        'priority_reuse':SOURCE_RUNS})
    print(digest(spec), flush=True)


def progress(stage, done, total, start, model):
    from source_binding_resources import resources

    elapsed = time.monotonic() - start
    print(json.dumps({'stage':stage, 'done':done, 'total':total, 'elapsed':round(elapsed,1),
                      'eta':round(elapsed*(total-done)/done,1) if done else None,
                      'cuda_allocated':model.t.cuda.memory_allocated(), **resources()}), flush=True)


def cpu_bits(tensor, torch):
    return tensor.contiguous().view(torch.uint16).cpu().numpy()


def packet(model, rows):
    from kv_length_shape import packet as right_padded

    p = right_padded(model, rows, PAD_WIDTH)
    t = model.t
    p['positions'] = t.as_tensor([[*r['token']['slots'], r['token']['read']] for r in rows], device='cuda')
    regions = t.zeros((len(rows),2,p['mask'].shape[-1]), device='cuda', dtype=t.bool)
    for i, row in enumerate(rows):
        for j in range(2):
            regions[i,j,row['token']['regions'][f'record{j}']] = True
    p['regions'] = regions
    vocab = model.model.lm_head.weight
    red, blue = [vocab[rows[0]['choices'][color]].float().mean(0) for color in COLORS]
    p['contrast'] = red-blue
    return p


def observation(model, layer, x, heads, q, k, v, p, mask):
    t = model.t
    pos = p['positions']
    b = t.arange(len(x), device=x.device)
    current = pos[:,2]
    qlast = q[b,:,current]
    key = k.repeat_interleave(model.groups, dim=1)
    value = v.repeat_interleave(model.groups, dim=1)
    attention = (t.einsum('bhd,bhsd->bhs', qlast.float(), key.float()) * 128**-.5)
    attention = attention.masked_fill(~mask[b,0,current][:,None,:], -t.inf).softmax(-1)
    weight = attention[:,:,None,:] * p['regions'][:,None,:,:]
    regional = t.einsum('bhrs,bhsd->bhrd', weight, value.float())
    read_back = t.einsum('bhs,bhsd->bhd', attention, value.float())
    answer_h = heads[b,current]
    err = ((read_back-answer_h.float()).norm(dim=-1) / answer_h.float().norm(dim=-1).clamp_min(1e-6))
    post_attention = x + layer.self_attn.o_proj(heads.reshape(*x.shape[:-1],model.width).contiguous())
    query = layer.post_attention_layernorm(post_attention)
    gate, up = layer.mlp.gate_proj(query), layer.mlp.up_proj(query)
    activation = layer.mlp.act_fn(gate) * up
    write = layer.self_attn.o_proj.weight.reshape(model.width,model.heads,128)
    read_direction = t.einsum('d,dhk->hk', p['contrast'], write.float())
    direct = t.einsum('bhrd,hd->bhr',regional,read_direction)
    preserved = {'hs':cpu_bits(x[b[:,None],pos], t), 'head_z':cpu_bits(answer_h,t),
            'head_region_z':regional.cpu().numpy(), 'head_mass':weight.sum(-1).cpu().numpy(),
            'head_direct':direct.cpu().numpy(),
            'head_error':err.cpu().numpy(), 'head_q':cpu_bits(qlast,t),
            'head_k':cpu_bits(k[b[:,None],:,pos[:,:2]],t), 'head_v':cpu_bits(v[b[:,None],:,pos[:,:2]],t),
            'gate':cpu_bits(gate[b,current],t), 'up':cpu_bits(up[b,current],t), 'activation':cpu_bits(activation[b,current],t)}
    return preserved, post_attention + layer.mlp.down_proj(activation)


def shard(model, rows, observe, done, total, start, edit=None):
    t = model.t
    panels = [packet(model, part) for part in batched(rows, BATCH)]
    for p in panels:
        p['fields'] = defaultdict(list)
    for j in range(len(model.layers)):
        if j % 5 == 0:
            progress('native' if observe else 'causal' if edit else 'behavior', done+j,total,start,model)
        with model.block(j) as layer:
            for p in panels:
                x, mask = p['x'].cuda(), p['mask'].cuda()
                q,k,v = model.qkv(layer,x,[a.cuda() for a in p['angles']])
                heads = model.attention(layer,q,k,v,mask)
                if observe:
                    observed, next_x = observation(model,layer,x,heads,q,k,v,p,mask)
                    for name,value in observed.items():
                        p['fields'][name].append(value)
                else:
                    next_x = model.residual(layer,x,heads)
                if edit and j == edit['block']:
                    replay_arms(model, layer, x, heads, p, edit)
                elif 'edited' in p:
                    if j == edit['receiver']['block']:
                        stage_receivers(model,layer,x,heads,p,mask,edit['receiver'])
                    else:
                        p['edited'] = [tail_step(model, layer, a, mask, p['angles']) for a in p['edited']]
                p['x'] = next_x.cpu()
    buffers = defaultdict(list)
    for p in panels:
        b = t.arange(len(p['rows']))
        c = p['c']
        final = p['x'][b,c].cuda()
        for name,values in p['fields'].items():
            buffers[name].append(np.stack(values,axis=1))
        if observe:
            buffers['final_hs'].append(cpu_bits(p['x'][b[:,None],p['positions'].cpu()],t))
        natural = model.logits(final).float().cpu().numpy()
        buffers['logits'].append(natural)
        if 'edited' in p:
            edited = np.stack([model.logits(x[b,c].cuda()).float().cpu().numpy() for x in p['edited']],axis=1)
            buffers['causal_logits'].append(edited)
            buffers['causal_dose'].append(p['dose'])
            buffers['causal_pre_o'].append(p['pre_o'])
            if 'receiver_delta' in p:
                buffers['receiver_delta'].append(p['receiver_delta'])
                buffers['receiver_dose'].append(p['receiver_dose'])
    return {name:np.concatenate(values) for name,values in buffers.items()}


def tail_step(model, layer, x, mask, angles):
    x = x.cuda()
    q,k,v = model.qkv(layer,x,[a.cuda() for a in angles])
    return model.residual(layer,x,model.attention(layer,q,k,v,mask)).cpu()


def matched_replacement(base, delta, weight, other_base, other_delta, other_weight):
    replaced = (base.float()+delta.float()).to(base.dtype)
    dose = ((replaced.float()-base.float())@weight.float().T).norm(dim=-1)
    control_dose = (other_delta.float()@other_weight.float().T).norm(dim=-1).clamp_min(1e-8)
    control = (other_base.float()+other_delta.float()*(dose/control_dose)[:,None]).to(other_base.dtype)
    control_dose = ((control.float()-other_base.float())@other_weight.float().T).norm(dim=-1)
    return replaced,control,dose,control_dose


def replay_arms(model, layer, x, heads, p, edit):
    t = model.t
    head,control = edit['head'],edit['control'][0]
    regional_z, regional_mass = zip(*(edit['regions'][r['case_id']] for r in p['rows']),strict=True)
    native = t.as_tensor(np.stack(regional_z),device='cuda')
    mass = t.as_tensor(np.stack(regional_mass),device='cuda')
    target = t.as_tensor([r['target'] for r in p['rows']],device='cuda')
    b,c = t.arange(len(x),device='cuda'),p['positions'][:,2]
    source = heads[b,c]
    write = layer.self_attn.o_proj.weight.reshape(model.width,model.heads,128)
    wt,wc = write[:,head],write[:,control]
    def deltas(h):
        target_z = native[b,h,target]
        m0,m1 = mass[b,h,target],mass[b,h,1-target]
        competitor = native[b,h,1-target] / m1.clamp_min(1e-8)[:,None]
        # Move target attention to the competitor, with Value fixed in both regions.
        route = t.where((m1>1e-8)[:,None],m0[:,None]*competitor-target_z,t.zeros_like(target_z))
        return -target_z,route
    (cut,route),(cut_ctrl,route_ctrl) = deltas(head),deltas(control)
    off,off_ctrl,d0,d1 = matched_replacement(source[:,head],cut,wt,source[:,control],cut_ctrl,wc)
    reroute,reroute_ctrl,d2,d3 = matched_replacement(source[:,head],route,wt,source[:,control],route_ctrl,wc)
    changes = [(head,source[:,head]),(head,off),(head,source[:,head].clone()),(control,off_ctrl),
               (head,reroute),(control,reroute_ctrl)]
    p['pre_o'] = cpu_bits(t.stack([z for _,z in changes],dim=1),t)
    p['dose'] = t.stack([d0,d1,d2,d3],dim=1).cpu().numpy()
    p['edited'] = []
    for h,new in changes:
        changed = heads.clone()
        changed[b,c,h] = new
        p['edited'].append(model.residual(layer,x,changed).cpu())


def mlp_state(layer, x, heads, width):
    attn = x + layer.self_attn.o_proj(heads.reshape(*x.shape[:-1],width).contiguous())
    normalized = layer.post_attention_layernorm(attn)
    gate,up = layer.mlp.gate_proj(normalized),layer.mlp.up_proj(normalized)
    return attn,gate,up,layer.mlp.act_fn(gate)*up


def stage_receivers(model, layer, x, heads, p, mask, selected):
    t = model.t
    blocked = p['edited'][1].cuda()
    q,k,v = model.qkv(layer,blocked,[a.cuda() for a in p['angles']])
    z = model.attention(layer,q,k,v,mask)
    edited,edit_g,edit_u,edit_a = mlp_state(layer,blocked,z,model.width)
    _,nat_g,nat_u,nat_a = mlp_state(layer,x,heads,model.width)
    b,c = t.arange(len(x),device='cuda'),p['positions'][:,2]
    units = t.as_tensor(selected['units'],device='cuda')
    control = t.as_tensor(selected['control'],device='cuda')
    def group(a,idx):
        return a[b[:,None],c[:,None],idx]
    before,other = group(edit_a,units),group(edit_a,control)
    delta = group(nat_a,units).float()-before.float()
    ctrl = group(nat_a,control).float()-other.float()
    w = layer.mlp.down_proj.weight
    restore,restore_control,d0,d1 = matched_replacement(before,delta,w[:,units],other,ctrl,w[:,control])
    mixed = []
    for indices,replacement in ((units,restore),(control,restore_control)):
        a = edit_a.clone()
        a[b[:,None],c[:,None],indices] = replacement
        mixed.append((edited+layer.mlp.down_proj(a)).cpu())
    p['receiver_delta'] = t.stack([group(native,units).float()-group(ablation,units).float()
        for native,ablation in [(nat_g,edit_g),(nat_u,edit_u),(nat_a,edit_a)]],dim=1).cpu().numpy()
    p['receiver_dose'] = t.stack([d0,d1],dim=1).cpu().numpy()
    p['edited'] = [tail_step(model,layer,a,mask,p['angles']) for a in p['edited']]+mixed


def color_score(logits, row, expected=False):
    red, blue = (np.logaddexp.reduce(logits[..., row['choices'][h]], axis=-1) for h in COLORS)
    return (red-blue) * (-1 if expected and row['expected'] == '蓝' else 1)


def score(rows, logits, tok, run_id):
    for row, z in zip(rows,logits,strict=True):
        top = int(z.argmax())
        margin = float(color_score(z,row))
        yield dict(case_id=row['case_id'], family_id=row['family_id'], run_id=run_id,
                   split=row['split'], length=row['length'], early=row['early'],
                   input=row['prompt'], expected=[row['expected'],row['expected']+'色'],
                   actual=tok.decode([top]), actual_token_id=top, red_minus_blue=margin,
                   signed_margin=margin if row['expected'] == '红' else -margin,
                   correct_first_token=top in row['choices'][row['expected']],
                   token_count=len(row['token']['ids']))


def gate(results):
    cells = defaultdict(list)
    for a,b in batched(results,2):
        if a['family_id'] != b['family_id']:
            raise ValueError('results contain a broken family pair')
        cells[(a['length'],a['early'])].append((min(a['signed_margin'],b['signed_margin']) > 0,
                    a['signed_margin']+b['signed_margin'] > 0,
                    a['correct_first_token'] and b['correct_first_token']))
    summary = []
    for (length,early), rows in sorted(cells.items()):
        paired,direction,first = map(int,np.sum(rows,axis=0))
        summary.append(dict(length=length,early=early,families=len(rows),paired=paired,direction=direction,
                            paired_native_first=first,passed=min(paired,direction,first)/len(rows)>=GATE))
    return {'cells':summary,'passed':len(summary)==4 and all(s['passed'] for s in summary)}


def decode(values):
    return (values.astype(np.uint32) << 16).view(np.float32)


def ci(values):
    values = np.asarray(values,dtype=np.float64)
    if not values.size:
        return None
    indices = np.random.default_rng(SEED).integers(0,len(values),size=(2000,len(values)))
    return np.quantile(values[indices].mean(axis=1),[.025,.975]).tolist()


def text_features(rows):
    matrix = []
    for r in rows:
        seq = r['token']['ids']
        histogram = np.bincount(np.asarray(seq)%48,minlength=48)/len(seq)
        # Include the explicit parity and visible color as strong text baselines.
        signs = [1 if c == '红' else -1 for c in r['assigned']]
        offsets = [p/len(seq) for p in r['token']['slots']]
        matrix.append([len(seq)/700,r['target'],int(r['early']),*signs,*offsets,
                       signs[r['target']],signs[r['target']]*r['target'],*histogram])
    return np.asarray(matrix)


def fit(x,y):
    mean, scale = x.mean(0), x.std(0).clip(min=1e-6)
    standardized = (x-mean)/scale
    weight = np.linalg.solve(standardized.T@standardized+RIDGE*np.eye(x.shape[1]),standardized.T@(y-y.mean()))
    return mean,scale,weight,y.mean()


def predict(x,f):
    mean,scale,weight,offset = f
    return (x-mean)/scale@weight+offset


def collect_features(raw, rows):
    h = decode(raw['hs'][:,EARLY])
    idx = np.arange(len(rows)); targets = np.array([r['target'] for r in rows])
    base = np.concatenate([h[:,2],h[idx,targets]-h[idx,1-targets]],axis=1)
    scores = np.array([color_score(z,r) for z,r in zip(raw['logits'],rows,strict=True)])
    signed = np.asarray([1 if r['expected']=='红' else -1 for r in rows])
    target_write = np.stack([raw['head_direct'][i,:,:,r['target']]-raw['head_direct'][i,:,:,1-r['target']]
                             for i,r in enumerate(rows)])
    head_norm = np.linalg.norm(decode(raw['head_z']),axis=-1)
    denom = head_norm.clip(min=.01)
    loc = (target_write/denom*signed[:,None,None]).sum(0)
    mlp_stat = []
    for i in range(raw['activation'].shape[1]):
        a = decode(raw['activation'][:,i])
        mlp_stat.append((a.sum(0,dtype=np.float64),np.square(a).sum(0,dtype=np.float64),signed@a))
    return base,scores,loc,np.asarray(mlp_stat)


def fit_models(x,y,text):
    f0 = fit(text,y)
    residual = y-predict(text,f0)
    std = x.std(0).clip(min=1e-6)
    rank = np.abs((x-x.mean(0)).T@residual/std)
    selected = np.argsort(-rank,kind='stable')[:FEATURES]
    random = np.random.default_rng(SEED).choice(np.setdiff1d(np.arange(x.shape[1]),selected),FEATURES,replace=False)
    f1 = fit(np.column_stack((text,x[:,selected])),y)
    fr = fit(np.column_stack((text,x[:,random])),y)
    return {'coordinate_ids':selected.tolist(),'same_budget_random':random.tolist(),
            'baseline':list_transform(f0),'candidate':list_transform(f1),'random':list_transform(fr)}


def source_target(masses, rows, block, head):
    m = masses[:,block,head]
    indices = np.arange(len(rows))
    t = np.asarray([r['target'] for r in rows])
    return m[indices,t]-m[indices,1-t]


def freeze(x, y, summaries, mlp, masses, rows, save_dir):
    text = text_features(rows)
    head_means = np.sum(summaries,axis=0)[:-1]/len(y)
    block,head = map(int,np.unravel_index(np.argmax(head_means),head_means.shape))
    controls = [int(h) for h in np.random.default_rng(SEED+block).permutation(head_means.shape[1]) if h != head]
    total = np.sum(mlp,axis=0)
    sd = np.sqrt(np.maximum(total[:,1]/len(y) - (total[:,0]/len(y))**2,1e-6))
    mlp_score = np.abs(total[:,2]/len(y)/sd)
    end = min(block+9,len(total))
    downstream = mlp_score[block+1:end]
    top = np.argsort(-downstream,kind='stable',axis=1)[:,:8]
    best = int(np.take_along_axis(downstream,top,axis=1).mean(1).argmax())
    units = top[best]
    receivers = np.random.default_rng(SEED+block+best).choice(
        np.setdiff1d(np.arange(downstream.shape[-1]),units),len(units),replace=False)
    record = {'early_boundary':EARLY,
              'head':head,'block':block,'control':[controls[0]],
              'receiver':{'block':best+block+1,'units':units.tolist(),'control':receivers.tolist()},
              'margin':fit_models(x,y,text),
              'source':fit_models(x,source_target(masses,rows,block,head),text)}
    record['candidate_sha256'] = digest(record)
    save(save_dir/'candidate.json',record)
    return record


def list_transform(f):
    return [x.tolist() if isinstance(x,np.ndarray) else float(x) for x in f]


def panel_prediction(record, rows, x, y):
    t = text_features(rows)
    f = lambda key: [np.asarray(x) for x in record[key]]
    estimates = {'baseline':predict(t,f('baseline')),
                 'candidate':predict(np.column_stack((t,x[:,record['coordinate_ids']])),f('candidate')),
                 'random':predict(np.column_stack((t,x[:,record['same_budget_random']])),f('random'))}
    losses = {key:((p-y)**2).reshape(-1,2).mean(1) for key,p in estimates.items()}
    mse = {key:float(a.mean()) for key,a in losses.items()}
    comparisons = {}
    for k in ('baseline','random'):
        interval = ci(losses[k]-losses['candidate'])
        frac = 1-mse['candidate']/max(mse[k],1e-12)
        comparisons[k] = {'fractional_mse_reduction':frac,'ci95_loss_reduction':interval,
                          'passes':bool(frac>=.02 and interval[0]>0)}
    return {'mse':mse,'comparisons':comparisons,'passed':all(x['passes'] for x in comparisons.values())}, estimates


def native_file(directory, fields, rows, name, artifacts):
    fields['case_ids'] = np.array([r['case_id'] for r in rows])
    path = check_write(directory/name,sum(a.nbytes for a in fields.values()) + 2**20)
    with staging_file(path) as draft, draft.open('wb') as f:
        np.savez(f,**fields)
    artifacts.append({'path':path.name,'role':'native_field','retention':'important'})
    save(directory/'artifacts.json',{'schema':'research_test_files.v1','files':artifacts})


def replay(model, rows, record, regions, save_dir, artifacts, stream):
    edit = record | {'regions':regions}
    n = len(rows)
    if n != 2 * REPLAY_FAMILIES:
        raise ValueError('unbalanced replay panel')
    report, rows_ok = [], []
    shard_count = math.ceil(n/SHARD)
    start = time.monotonic()
    for j, part in enumerate(batched(rows,SHARD)):
        raw = shard(model,part,False,j*len(model.layers),shard_count*len(model.layers),start,edit=edit)
        native_file(save_dir,raw,part,f'causal-{part[0]["split"]}-{j:03d}.npz',artifacts)
        for i,r in enumerate(part):
            z_all = raw['causal_logits'][i]
            sham,blocked,restored,control,rerouted,route_control,received,receiver_control = z_all
            ref = raw['logits'][i]
            m = [float(color_score(z,r,True)) for z in z_all]
            dose,ctrl,rdose,rctrl = map(float,raw['causal_dose'][i])
            recv,recv_ctrl=map(float,raw['receiver_dose'][i])
            proof = bool(np.array_equal(sham,ref) and np.array_equal(restored,sham))
            def match(a,b):
                return bool(proof and a>.01 and .9<=b/a<=1.1)
            report.append({'case_id':r['case_id'],'family_id':r['family_id'],'margins':m,'dose':dose,
                           'control_dose':ctrl,'eligible':match(dose,ctrl),'sham_and_restore_exact':proof,
                           'route_dose':rdose,'route_control_dose':rctrl,'route_eligible':match(rdose,rctrl),
                           'receiver_dose':recv,'receiver_control_dose':recv_ctrl,'receiver_eligible':match(recv,recv_ctrl),
                           'native_output_tokens':[int(z.argmax()) for z in z_all]})
            stream.write(canonical(report[-1])+b'\n')
        stream.flush()
    for a,b in batched(report,2):
        if a['family_id'] == b['family_id'] and a['eligible'] and b['eligible']:
            rows_ok.append([(r['margins'][3]-r['margins'][1],r['margins'][2]-r['margins'][1]) for r in (a,b)])
    pair_effects=np.asarray(rows_ok).mean(1) if rows_ok else np.empty((0,2))
    selective, recovery = (pair_effects[:,i] for i in range(2))
    floatmean=lambda x:float(x.mean()) if len(x) else None
    ci_sel,ci_rec = ci(selective),ci(recovery)
    extras = {}
    for name, eligibility, a, b in [('reroute_vs_control','route_eligible',5,4),
                                    ('receiver_rescue_vs_control','receiver_eligible',6,7)]:
        effects = [sum(r['margins'][a]-r['margins'][b] for r in pair)/2 for pair in batched(report,2)
                   if all(r[eligibility] for r in pair)]
        interval = ci(effects)
        extras[name] = {'families':len(effects),'effect':floatmean(np.asarray(effects)),
                        'ci95':interval,'passed':bool(len(effects)>=REPLAY_FAMILIES/2
                                                     and np.mean(effects)>=.10 and interval[0]>0)}
    return {'families':n//2,'matched_families':len(rows_ok),'selective_margin_loss':floatmean(selective),
            'ci95_selective':ci_sel,'native_recovery':floatmean(recovery),'ci95_recovery':ci_rec,
            'sham_or_restore_mismatch':sum(not r['sham_and_restore_exact'] for r in report),
            'diagnostic_arms':extras,
            'passed':bool(len(rows_ok)>=REPLAY_FAMILIES/2 and np.mean(selective)>=.10 and ci_sel[0]>0 and ci_rec[0]>0
                          and all(arm['passed'] for arm in extras.values())),
            'scope':'route mass swap with original V, source-region removal/recovery and downstream A rescue; all later original operators run live'}


def collect():
    if not {'AI2050_TEST_WORK_DIR','AI2050_TEST_QUESTIONS'} <= os.environ.keys():
        raise SystemExit('The center preflight and registered routine entry are required before CUDA.')
    path = Path(os.environ['AI2050_TEST_QUESTIONS'])
    save_dir = Path(os.environ['AI2050_TEST_WORK_DIR'])
    plan = json.loads((path.parent/'protocol.json').read_bytes())
    registry = json.loads((path.parent/'review.json').read_bytes())
    if (registry.get('archive_state') != 'pending' or not registry.get('server_run_id')
            or sources() != plan['analysis']['selection']['sources']
            or file_sha(path) != plan['dataset']['questions_file_sha256']):
        raise ValueError('verified registration, frozen source and material identity required')
    preflight = json.loads((path.parent/'preflight.json').read_bytes())
    if not preflight.get('preflight_id') or preflight.get('plan_sha256') != digest(plan):
        raise ValueError('preflight does not bind the frozen analysis')
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    for pair in batched(rows,2):
        validate_pair(pair)
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    import torch

    print(f'Verifying local model for {registry["server_run_id"]}',flush=True)
    checked_model_snapshot()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    save(save_dir/'native-format.json', {
        'array_index':'case_ids identifies every row; layers and components are zero-based',
        'bf16_encoding':'uint16 stores native BF16 bits. Decode as uint32<<16 viewed as float32.',
        'hs':['case','block input','source 0, source 1, query','residual coordinate'],
        'final_hs':['case','source 0, source 1, query','residual coordinate before final norm'],
        'head_z':['case','block','query head','pre-O channel'],
        'head_region_z':['case','block','query head','record','pre-O channel; FP32 alpha*V'],
        'head_mass':['case','block','query head','record'],
        'head_direct':['case','block','query head','record; approximate before global normalization'],
        'head_error':['case','block','query head; relative norm against native SDPA'],
        'head_q':['case','block','query head','channel after RoPE'],
        'head_k_head_v':['case','block','source color position','shared KV head','channel'],
        'gate_up_activation':['case','block','all native MLP units at query'],
        'logits':['case','full vocabulary'],
        'causal_arms':['sham','source write removed','native head restored','write control',
                       'source mass rerouted','route control','receiver restored','receiver control'],
        'causal_dose':['write','write control','reroute','route control'],
        'receiver_dose':['native receiver recovery','receiver control'],
        'receiver_delta':['case','G, U, A','selected MLP unit'],
    })
    artifacts=[{'path':'native-format.json','role':'reproducibility','retention':'core'}]
    result = {'run_id':registry['server_run_id'],'snapshot':SNAPSHOT,'behavior':{},'prediction':{},'intervention':{},
              'status':'awaiting_pilot','completed_views':0,'missing':[]}
    candidate = None
    region_panels = {}
    with GpuLease(), torch.inference_mode():
        torch.set_num_threads(4)
        torch.manual_seed(SEED)
        print('Loading BF16 streaming blocks',flush=True)
        model=Engine()
        try:
            with (save_dir/'case_results.jsonl').open('wb') as stream, (save_dir/'predictions.jsonl').open('wb') as pred_stream:
                for split in SPLITS:
                    records = [row for row in rows if row['split']==split]
                    observed = split!='pilot'
                    values, y, summary, mlp, scored, errors, masses = [], [], [], [], [], [], []
                    start = time.monotonic()
                    shards = math.ceil(len(records)/SHARD)
                    used=defaultdict(list)
                    for i, members in enumerate(batched(records,SHARD)):
                        raw=shard(model,members,observed,i*len(model.layers),shards*len(model.layers),start)
                        for one in score(members,raw['logits'],model.tok,registry['server_run_id']):
                            stream.write(canonical(one)+b'\n')
                            scored.append(one)
                        stream.flush()
                        if observed:
                            x_part,y_part,loc,receiver_stat=collect_features(raw,members)
                            values.append(x_part);y.append(y_part);summary.append(loc);mlp.append(receiver_stat)
                            masses.append(raw['head_mass'])
                            errors.append(raw['head_error'].ravel())
                            if candidate:
                                for loc,row in enumerate(members):
                                    used[row['case_id']] = (raw['head_region_z'][loc,candidate['block']].copy(),
                                                            raw['head_mass'][loc,candidate['block']].copy())
                        native_file(save_dir,raw,members,f'native-{split}-{i:03d}.npz',artifacts)
                        result['completed_views']+=len(members)
                        progress(split,len(scored),len(records),start,model)
                    result['behavior'][split]=gate(scored)
                    if observed:
                        result['behavior'][split]['source_value_reconstruction_p95']=float(np.quantile(np.concatenate(errors),.95))
                    if not result['behavior'][split]['passed']:
                        result['status']='behavior_stopped:'+split
                        break
                    if observed and result['behavior'][split]['source_value_reconstruction_p95'] > .015:
                        result['status']='numeric_stopped:'+split
                        break
                    if split=='discovery':
                        candidate=freeze(np.concatenate(values),np.concatenate(y),summary,mlp,
                                         np.concatenate(masses),records,save_dir)
                    elif split in ('confirm','heldout_frame'):
                        raw_features=np.concatenate(values)
                        source=source_target(np.concatenate(masses),records,candidate['block'],candidate['head'])
                        metrics, est=panel_prediction(candidate['margin'],records,raw_features,np.concatenate(y))
                        source_metrics,source_est=panel_prediction(candidate['source'],records,raw_features,source)
                        result['prediction'][split]={'margin':metrics,'source':source_metrics,
                                                     'passed':metrics['passed'] and source_metrics['passed']}
                        for pos,r in enumerate(records):
                            pred_stream.write(canonical({'case_id':r['case_id'],'family_id':r['family_id'],
                                         'margin':{k:float(v[pos]) for k,v in est.items()}, 'source_mass_gap':float(source[pos]),
                                         'predicted_source_mass_gap':{k:float(v[pos]) for k,v in source_est.items()}})+b'\n')
                        pred_stream.flush()
                        region_panels[split]=(records,used)
                    result['status']='passed_behavior:'+split
                    save(save_dir/'conclusion.json',result)
            if len(result['prediction'])==2 and all(x['passed'] for x in result['prediction'].values()):
                with (save_dir/'interventions.jsonl').open('wb') as stream:
                    for split,(records,regions) in region_panels.items():
                        pairs=list(batched(records,2))
                        rng=np.random.default_rng(SEED)
                        replay_indices=sorted(rng.choice(len(pairs),REPLAY_FAMILIES,replace=False))
                        panel=[r for i in replay_indices for r in pairs[i]]
                        result['intervention'][split]=replay(model,panel,candidate,regions,save_dir,artifacts,stream)
                result['status']='causal_supported' if all(x['passed'] for x in result['intervention'].values()) else 'causal_unresolved'
            elif result['status']=='passed_behavior:heldout_frame':
                result['status']='prediction_stopped'
        finally:
            model.close()
    result['missing']=[s for s in SPLITS if s not in result['behavior']]
    if not result['intervention']:
        result['missing'].append('intervention_after_both_prediction_gates')
    for name in ('candidate.json','predictions.jsonl','interventions.jsonl'):
        if (save_dir/name).is_file() and (save_dir/name).stat().st_size:
            artifacts.append({'path':name,'role':'derived' if name!='candidate.json' else 'reproducibility','retention':'important'})
    save(save_dir/'artifacts.json',{'schema':'research_test_files.v1','files':artifacts})
    save(save_dir/'conclusion.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['prepare']:
        prepare()
    elif sys.argv[1:] == ['collect']:
        collect()
    else:
        raise SystemExit('Expected prepare or collect')
