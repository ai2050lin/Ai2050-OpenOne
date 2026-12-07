"""Test the direct B39 noun-to-answer Value edge on the opened white four-arm panel."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

import b39_late_role_natural as telemetry
import b39_role_native as controls
import b39_role_panel as panel
from deploy.test_archive_client import runtime_identity, save
from green_source_shape_technical import (CENTER, TOKEN_FILE, Center, assert_closed,
                                         bounded_engine, snapshot, GpuLease)
from shared.dist_protocol.test_archive import digest, validate_plan


OUT = panel.HERE/'result/white_noun_direct_edge_v1'
FIELDS = OUT.parent/'white_source_shape_field_discovery_v1'
RULES = OUT.parent/'white_source_shape_community_preregister_v1'
K = OUT.parent/'white_source_shape_field_preflight_v1'
PILOT = OUT.parent/'white_source_shape_field_calibration_v1'
RECEIVER = OUT.parent/'colour_community_fixed_groups_v1'
METHOD = 'white-noun-to-b39-vo-direct-edge.v1'
LIMIT = 720
CONTRACT = dict(method=METHOD, boundary='B39 answer query; all tokens in bare noun span; one query head; Q/K and other attention mass unchanged',
    discovery='Original 30 fit families frame 0 only. For each head approximate its isolated V/O write and G/U/A change after native RMSNorm. Rank by median recall-minus-copy estimated receiver-group white-gray-margin loss. Primary candidate must have positive recall loss and recall-minus-copy in fit. Do not choose another head after held-out measurements.',
    check='Use original archived full batch grouping and BF16 width. Require all clean first tokens and the frozen-group observed B39 G/U/A plus B39 input residual match their original archive bitwise. Require own native source restore returns G/U/A and logits bitwise.',
    evaluation='Remaining 16 already-exposed families, in both frames. No independent prospective inference. Within each frame require >=12 families with BF16 actual post-attention dose >=.01 and control within 5% and |cos|<=.10 in recall and copy. Bootstrap 10000 whole-family draws (seed 370407) and corrected one-sided lower bounds across four contrasts per frame. Recall loss and recall-minus-copy loss require mean >=.25 plus bound >0; recall loss minus matched control loss requires >0 lower bound; restoration of the same sample frozen receiver activations must recover mean >=25% of total recall loss and corrected lower bound of raw restored improvement >0. Shape and gray foil are descriptive.',
    alternatives='A null B39 direct edge leaves earlier heads/MLPs, multi-hop routes, and groups other than the frozen receiver open. Fixed white–gray margin is not an answer-flip gate. No new families or lockbox; do not retest preregistered community criteria.')


def prefreeze():
    center = Center(CENTER,TOKEN_FILE)
    print('Checking centre access and sealed holdout metadata.',flush=True)
    assert_closed(center)
    hits = center.request('/api/test-archive/runs?method='+METHOD+'&limit=10')
    if hits['total'] or OUT.exists():
        raise ValueError('Existing analysis or material requires inspection rather than duplicate run')
    dest = panel.check_write(OUT,32*2**20,operation='白色原生直接边预注册')
    parents = {}
    for tag,path,needs in (('fields',FIELDS,('questions.jsonl','protocol.json','case_results.json','conclusion.json')),
                            ('rules',RULES,('frozen-graph-rules.json','conclusion.json')),
                            ('calibration',PILOT,('native-00.npz','questions.jsonl')),
                            ('receiver',RECEIVER,('fixed-groups.json','conclusion.json'))):
        attested = panel.read(path/'server-receipt.json')
        print(f'Checking {tag} receipt and local inputs.',flush=True)
        remote = center.request('/api/test-archive/runs/'+attested['run_id']+'/receipt?verify=false')
        if remote['receipt_sha256']!=attested['receipt_sha256'] or remote['archive_state']!='server_verified':
            raise ValueError('Incompatible parent receipt: '+tag)
        hashes = {a['name']:a['sha256'] for a in remote['artifacts']}
        if any(panel.file_sha(path/n)!=hashes[n] for n in needs):
            raise ValueError('Source file differs: '+tag)
        parents[tag] = {'run_id':remote['run_id'],'sha256':remote['receipt_sha256'],'files':hashes}
    rules = panel.read(RULES/'frozen-graph-rules.json')
    receiver = panel.read(RECEIVER/'fixed-groups.json')['groups']['candidate_white']
    prior = panel.read(FIELDS/'protocol.json')
    qpath = FIELDS/'questions.jsonl'
    cases = panel.lines(qpath)
    if len(cases)!=384 or len(receiver)!=32 or not panel.read(FIELDS/'readback.json')['all_objects_read_back']:
        raise ValueError('Wrong panel or frozen B39 receiver')
    dependencies = [Path(telemetry.__file__),Path(controls.__file__),Path(panel.__file__),
        panel.HERE/'green_source_shape_technical.py',panel.HERE/'c022_bounded_bf16_reader.py',
        panel.ROOT/'tests/glm5/kv_bf_q14.py']
    code = panel.file_sha(Path(__file__))
    kwargs = ['run']
    freeze = dict(contract=CONTRACT,split=rules['split'],receiver=receiver,parents=parents,
                  dependencies={str(p.relative_to(panel.ROOT)):panel.file_sha(p) for p in dependencies},
                  palette=panel.read(K/'frozen-contract.json')['palette'],max_gpu_seconds=LIMIT,
                  open_reuse=True,release_of_sealed_data=False)
    plan = prior | dict(title='Qwen3-14B白色回忆 · B39物名直达 V/O 与固定 G/U 接收组',
        objective='用同一白色首词辨别一条可按物名预测的直接门值读取边。',
        principle='只删除物名的加权 Value 写入，保持该头的注意力分配；实测 B39 门值、同位等幅对照和同题救援。',
        hypothesis='一个 answer-query head 的 noun V/O 写入对回忆的白灰分差强于同词抄白，且部分经固定 B39 组传递。',
        alternatives='旁路、上游层、中继、同头其他来源、位置或写入方向造成的非特异差异。',
        criteria=CONTRACT['evaluation'],entrypoint_sha256=code,execution_args=kwargs)
    plan['dataset'] |= dict(id='white-source-shape-b39-direct-edge-open',revision='1',questions_file_sha256=panel.file_sha(qpath))
    plan['acquisition'] |= dict(code_sha256=digest(freeze['dependencies']|{Path(__file__).name:code}),
        entrypoint_sha256=code,questions_file_sha256=panel.file_sha(qpath),environment_sha256=digest(runtime_identity()),
        generation=dict(steps=1,batch=16,width=96,script_args=kwargs,thinking=False),
        capture=dict(layers=[39],readouts=['answer query','noun span'],targets=['B39/U'+str(i) for i in receiver],
                     boundary=CONTRACT['boundary']))
    plan['analysis'] = dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(CONTRACT),selection=freeze,
                            required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility'])
    validate_plan(plan)
    dest.mkdir(exist_ok=False)
    save(dest/'protocol.json',plan)
    save(dest/'centre-search.json',hits)
    shutil.copyfile(qpath,dest/'questions.jsonl')
    print(digest(plan), flush=True)


def original_batches(question_map):
    sets = defaultdict(list)
    for r in panel.read(FIELDS/'case_results.json'):
        path = FIELDS/r['artifact'] if 'artifact' in r else PILOT/r['parent_native_values']['name']
        sets[path].append((r['artifact_row'],r['case_id']))
    if len(sets)!=24 or any(sorted(i for i,_ in m)!=list(range(16)) for m in sets.values()):
        raise ValueError('Archived native batching differs')
    return [(path,[question_map[c] for _,c in sorted(index)]) for path,index in sets.items()]


def make_batch(engine, rows):
    t = engine.t
    pad = [96-len(q['input_ids']) for q in rows]
    ids = t.tensor([[engine.tok.pad_token_id]*p+q['input_ids'] for q,p in zip(rows,pad)],device='cuda')
    token = t.arange(96,device='cuda')
    valid = token[None,:]>=t.tensor(pad,device='cuda')[:,None]
    position = (valid.cumsum(-1)-1).masked_fill(~valid,0)
    causal = valid[:,None,None,:] & (token[:,None]>=token[None,:])[None,None]
    noun = t.zeros_like(valid)
    for b,(q,p) in enumerate(zip(rows,pad)):
        noun[b,[p+i for i in q['noun_span']]] = True
    return dict(rows=rows,x=engine.decoder.embed_tokens(ids).cpu(),valid=valid,position=position,mask=causal,noun=noun)


def objective(t,z,palette):
    return z[:,palette['white']].float().logsumexp(1)-z[:,palette['gray']].float().logsumexp(1)


def leaf(engine,layer,x,z):
    p = x+layer.self_attn.o_proj(z)
    n = layer.post_attention_layernorm(p)
    g,u = layer.mlp.gate_proj(n), layer.mlp.up_proj(n)
    return p,g,u,layer.mlp.act_fn(g)*u


def result(engine,layer,p,a):
    y = p+layer.mlp.down_proj(a)
    return y,engine.logits(y[:,-1])


def clean_batch(engine,layer,batch,units,bindings):
    t = engine.t
    x = batch['x'].cuda()
    q,k,v = engine.qkv(layer,x,engine.rope(x,batch['position']))
    z = engine.attention(layer,q,k,v,batch['mask']).reshape_as(x).contiguous()
    p,g,u,a = leaf(engine,layer,x,z)
    y,scores = result(engine,layer,p,a)
    src = batch['archive']
    expected_sha = bindings['fields' if src.parent==FIELDS else 'calibration']['files'][src.name]
    if panel.file_sha(src)!=expected_sha:
        raise ValueError(f'Archive object changed {src.name}')
    with np.load(src,allow_pickle=False) as f:
        indices = units.tolist()
        assert f['ids'].tolist()==[q['case_id'] for q in batch['rows']]
        pairs = [('g',g),('u',u),('a',a)]
        if not (all(np.array_equal(actual[:,-1,units].contiguous().view(t.uint16).cpu().numpy(),
                                   f[key][:,39,2][:,indices]) for key,actual in pairs)
                and np.array_equal(x[:,-1].contiguous().view(t.uint16).cpu().numpy(),f['residual'][:,39,2])
                and scores.argmax(1).tolist()==[row['original_first'] for row in batch['rows']]):
            raise ArithmeticError(f'Archived B39 raw or first-token replay differs: {src.name}')
    weight = engine.read(q[:,:,-1:],k,batch['valid'][:,None,None,:]).squeeze(-2)
    parts = t.einsum('nhs,nshd->nhd',weight*batch['noun'][:,None,:],v.repeat_interleave(engine.groups,dim=1).transpose(1,2).float())
    return x,z,p,g,u,a,y,scores,parts


def estimate(engine,layer,batch,base,units,palette):
    t = engine.t
    _,_,p,g0,u0,a,y,scores,parts = base
    w_o = layer.self_attn.o_proj.weight.float().reshape(5120,40,128)
    moves = t.einsum('nhd,ohd->nho',parts,w_o)
    normalized = layer.post_attention_layernorm((p[:,-1,None].float()-moves).bfloat16()).float()
    g = normalized @ layer.mlp.gate_proj.weight[units].float().T
    u = normalized @ layer.mlp.up_proj.weight[units].float().T
    norm0 = layer.post_attention_layernorm(p[:,-1]).float()
    g += (g0[:,-1,units].float()-norm0@layer.mlp.gate_proj.weight[units].float().T)[:,None]
    u += (u0[:,-1,units].float()-norm0@layer.mlp.up_proj.weight[units].float().T)[:,None]
    ac = t.nn.functional.silu(g)*u
    output = engine.model.lm_head.weight
    white,gray = palette['white'],palette['gray']
    cov = (scores[:,white].float().softmax(1)@output[white].float()-scores[:,gray].float().softmax(1)@output[gray].float())
    cov *= engine.decoder.norm.weight.float()
    r = y[:,-1].float()
    rms = (r.square().mean(1,keepdim=True)+engine.decoder.norm.variance_epsilon).sqrt()
    d = cov/rms-r*(r*cov).mean(1,keepdim=True)/rms**3
    slopes = d@layer.mlp.down_proj.weight[:,units].float()
    return t.einsum('nhu,nu->nh',a[:,-1,units].float()[:,None]-ac,slopes).cpu().numpy()


def perturb(engine,layer,batch,base,units,palette,head):
    t = engine.t
    x,z,p,g,u,a,y,scores,parts = base
    width = 128
    sl = slice(head*width,(head+1)*width)
    modified = z.clone()
    modified[:,-1,sl]=(z[:,-1,sl].float()-parts[:,head]).to(z.dtype)
    changed,g1,u1,a1 = leaf(engine,layer,x,modified)
    edited_y,edited_scores = result(engine,layer,changed,a1)
    # Match actual early residual displacement, not the nominal head vector.
    ctrl,matched = controls.choose_rotation(p[:,-1],changed[:,-1],[q['case_id'] for q in batch['rows']])
    eps = (changed[:,-1].float()-p[:,-1].float())
    eps_ctrl = ctrl.float()-p[:,-1].float()
    ctrl_post = p.clone()
    ctrl_post[:,-1] = ctrl
    ctrl_y = ctrl_post+layer.mlp(layer.post_attention_layernorm(ctrl_post))
    ctrl_scores = engine.logits(ctrl_y[:,-1])
    same = a1.clone()
    same[:,-1,units] = a[:,-1,units]
    _,rescue = result(engine,layer,changed,same)
    modified[:,-1,sl] = z[:,-1,sl]
    p2,g2,u2,a2 = leaf(engine,layer,x,modified)
    y2,s2 = result(engine,layer,p2,a2)
    if not all(t.equal(before,after) for before,after in ((p,p2),(g,g2),(u,u2),(a,a2),(y,y2),(scores,s2))):
        raise ArithmeticError('Native restoration did not return the exact clean original')
    reg = [objective(t,m,palette).tolist() for m in (scores,edited_scores,ctrl_scores,rescue)]
    save_gu = [v[:,-1,units].float().tolist() for v in (g,u,a,g1,u1,a1)]
    size = eps.norm(dim=1)
    size_ctrl = eps_ctrl.norm(dim=1)
    cos = (eps*eps_ctrl).sum(1)/(size*size_ctrl).clamp_min(1e-12)
    tz = [m.argmax(1).tolist() for m in (scores,edited_scores,ctrl_scores,rescue)]
    out = []
    for j,q in enumerate(batch['rows']):
        valid = float(size[j])>=.01 and isinstance(matched[j],int)
        vals = [s[j] for s in reg]
        out.append(dict(case_id=q['case_id'],family=q['family_id'],frame=q['frame'],arm=q['arm'],
                        margin=dict(zip(('clean','blocked','control','rescue'),vals,strict=True)),
                        first=[s[j] for s in tz],eligible=valid,native_source_restored=True,
                        dose=float(size[j]),control_dose=float(size_ctrl[j]),control_cosine=float(cos[j]),
                        fields=dict(zip(('G','U','A','blocked_G','blocked_U','blocked_A'),[v[j] for v in save_gu],strict=True))))
    return out


def score(rows):
    families = defaultdict(dict)
    for r in rows:
        families[r['frame'],r['family']][r['arm']] = r
    output = {}
    for f in (0,1):
        pair = [rs for (frame,_),rs in families.items() if f==frame and all(rs[a]['eligible'] for a in ('recall','copy'))]
        m = lambda r,arm: r['margin'][arm]
        vals = []
        for item in pair:
            r,c = item['recall'],item['copy']
            drop = m(r,'clean')-m(r,'blocked')
            fallback = m(c,'clean')-m(c,'blocked')
            vals.append([drop,drop-fallback,m(r,'control')-m(r,'blocked'),m(r,'rescue')-m(r,'blocked')])
        if len(vals)<12:
            output[str(f)] = dict(passed=False, eligible_pairs=len(vals))
            continue
        arr = np.asarray(vals)
        means = arr.mean(0)
        draw = np.random.default_rng(370407+f).integers(len(vals),size=(10000,len(vals)))
        low = np.quantile(arr[draw].mean(1),.05/8,axis=0)
        names = ('recall_loss','recall_minus_copy','recall_over_matched','receiver_rescue')
        passed = bool(np.all(low>0) and np.all(means[:2]>=.25) and means[3]>=.25*means[0])
        output[str(f)] = dict(passed=passed,eligible_pairs=len(vals),stats={n:{'mean':float(a),'lower':float(b)}
                            for n,a,b in zip(names,means,low,strict=True)})
    return output


def acquire(work,plan,rows):
    import torch as t
    sys.path.insert(0,str(panel.ROOT/'tests/glm5'))
    from kv_bf_q14 import Engine

    frozen = plan['analysis']['selection']
    palette = frozen['palette']
    fit_ids = set(frozen['split']['fit_families'])
    held_ids = set(frozen['split']['eval_families'])
    def fit(q): return q['family_id'] in fit_ids and q['frame']==0 and q['arm'] in ('recall','copy')
    def held(q): return q['family_id'] in held_ids

    def log(s): print(s,flush=True)
    start = time.monotonic()
    log('Open white native replay 0/39 blocks, candidate not selected.')
    if snapshot(panel.MODEL)!=plan['acquisition']['model_snapshot'] or not t.cuda.is_bf16_supported():
        raise ValueError('Native B39 snapshot or CUDA BF16 differs')
    expected = original_batches({q['case_id']:q for q in rows})
    with GpuLease(),t.inference_mode():
        engine = bounded_engine(Engine)()
        try:
            units = t.tensor(frozen['receiver'],device='cuda')
            packs = [make_batch(engine,rs)|{'archive':p} for p,rs in expected if any(fit(q) or held(q) for q in rs)]
            for j in range(39):
                if time.monotonic()-start>LIMIT-150:
                    raise TimeoutError('Frozen time budget reached in prefill')
                with engine.block(j) as layer:
                    for data in packs:
                        x = data['x'].cuda()
                        q,k,v = engine.qkv(layer,x,engine.rope(x,data['position']))
                        data['x']=engine.residual(layer,x,engine.attention(layer,q,k,v,data['mask'])).cpu()
                if j%6==5 or j==38:
                    elapsed = time.monotonic()-start
                    log(f'Prefill {j+1}/39, elapsed={elapsed:.1f}s ETA={elapsed*(38-j)/(j+1):.1f}s '
                        f'cuda_peak={t.cuda.max_memory_allocated()} shared={telemetry.shared_memory()}')
            with engine.block(39) as layer:
                pairs = defaultdict(dict)
                for data in packs:
                    if any(fit(q) for q in data['rows']):
                        clean = clean_batch(engine,layer,data,units,frozen['parents'])
                        estimates = estimate(engine,layer,data,clean,units,palette)
                        for q,s in zip(data['rows'],estimates,strict=True):
                            if fit(q): pairs[q['family_id']][q['arm']]=s
                        del clean
                if len(pairs)!=30 or any(set(d)!={'recall','copy'} for d in pairs.values()):
                    raise ValueError('Discovery family pairing invalid')
                recall = np.stack([d['recall'] for d in pairs.values()])
                copy = np.stack([d['copy'] for d in pairs.values()])
                rank = np.median(recall-copy,axis=0)
                rn = np.median(recall,axis=0)
                idx = np.flatnonzero((rank>0)&(rn>0))
                decision = int(idx[np.argmax(rank[idx])]) if len(idx) else None
                save(work/'frozen-edge.json',dict(head=decision,fit_median_recall=rn.tolist(),
                     fit_median_source_advantage=rank.tolist(),fit_family_ids=list(pairs),receiver=frozen['receiver']))
                log(f'Fit freeze complete. B39 head {decision}; held-out effects have not been scored.')
                if decision is None:
                    return [],dict(gate=False,head=None,reason='no positive fit candidate',seconds=time.monotonic()-start)
                captured = []
                for data in packs:
                    if not any(held(q) for q in data['rows']): continue
                    if time.monotonic()-start>LIMIT:
                        raise TimeoutError('Frozen time budget reached during blocked validation')
                    original = clean_batch(engine,layer,data,units,frozen['parents'])
                    arm = perturb(engine,layer,data,original,units,palette,decision)
                    captured.extend(r for q,r in zip(data['rows'],arm,strict=True) if held(q))
                    del original
                    panel.atomic(work/'case_results.jsonl',b''.join(panel.canonical(r) for r in captured))
                    log(f'B39 candidate eval {len(captured)}/128, elapsed={time.monotonic()-start:.1f}s '
                        f'cuda_peak={t.cuda.max_memory_allocated()} shared={telemetry.shared_memory()}')
        finally:
            engine.close()
    if len(captured)!=128:
        raise ArithmeticError('Open holdout coverage differs')
    summary = score(captured)
    return captured,dict(head=decision,frames=summary,gate=all(x['passed'] for x in summary.values()),
                          seconds=time.monotonic()-start,prior_community_gate_reused=False)


def run():
    work = Path(os.environ['AI2050_TEST_WORK_DIR'])
    rows = panel.lines(Path(os.environ['AI2050_TEST_QUESTIONS']))
    plan = panel.read(OUT/'protocol.json')
    if digest([q['input_ids'] for q in rows])!=plan['acquisition']['inputs_sha256'] or any(
            panel.file_sha(panel.ROOT/name)!=expected for name,expected in plan['analysis']['selection']['dependencies'].items()):
        raise ValueError('Frozen inputs or dependencies changed')
    save(work/'artifacts.json',dict(schema='research_test_files.v1',files=[]))
    try:
        captured,summary = acquire(work,plan,rows)
        if not (work/'case_results.jsonl').exists(): panel.atomic(work/'case_results.jsonl',b'')
        if (work/'frozen-edge.json').exists():
            save(work/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(
                 path='frozen-edge.json',role='evidence',retention='core')]))
        save(work/'conclusion.json',summary|dict(executed_to_completion=True,heldout_cases=len(captured),
                     independent_family_test=False,old_lockbox_access=False))
        print(summary,flush=True)
    except (Exception,KeyboardInterrupt) as exc:
        if not (work/'case_results.jsonl').exists(): panel.atomic(work/'case_results.jsonl',b'')
        save(work/'conclusion.json',dict(executed_to_completion=False,gate=None,error=f'{type(exc).__name__}: {exc}',
                                       old_lockbox_access=False))
        raise


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','run'))
    (prefreeze if p.parse_args().mode=='freeze' else run)()
