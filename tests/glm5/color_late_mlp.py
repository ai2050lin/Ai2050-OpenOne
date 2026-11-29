"""Localize late color-selection writes and validate native MLP recovery."""

from collections import defaultdict
from itertools import batched
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
ENTRY = ROOT/'tests/glm5/color_late_mlp.py'
sys.path[:0] = [str(ROOT), str(ENTRY.parent)]
import color_residual_bypass as previous
import color_source_receiver as source
from color_source_receiver import BATCH, PAD, SOURCE, HEAD, prior, read
from deploy.storage_policy import checked_dir, check_write
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan

OUT = ROOT/'tests/glm5/result/color_late_mlp_14b_v1'
PARENT = previous.OUT/'run-storage/scratch/routine/run-ob2p0gs1'
PARTIAL = OUT/'run-storage/scratch/routine/run-3fpkn29l'
LAYERS = tuple(range(previous.MID, 40))
PANELS = ('confirm', 'new_frame')
SEED = 31162246
FAMILIES = 16
PAIR_CAP = 16
CHUNK = 32
METHOD = 'color-late-mlp.v1'
FLIP = 'crb-heldout_frame-query_swap-017-0'
ARMS = ('attn', 'whole', 'group')
GATES = ('gate', 'up')


def versions():
    return previous.versions() | {ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}


def parent():
    receipt = read(PARENT/'server-receipt.json')
    if not (receipt['archive_state']=='server_verified' and receipt['readback_verified']):
        raise ValueError('verified Phase 3115 receipt required')
    artifacts = {item['name']:item['sha256'] for item in receipt['artifacts']}
    names = ['questions.jsonl','case_results.jsonl','protocol.json'] + [
        f'{split}-{contrast}-field.npz' for split in previous.COHORTS for contrast in source.CONTRASTS]
    hashes = {}
    for name in names:
        hashes[name] = file_sha(PARENT/name)
        if artifacts.get(name)!=hashes[name]:
            raise ValueError(f'parent artifact mismatch: {name}')
    return receipt, hashes


def build_new(tokenizer):
    choices = {color:[tokenizer.encode(word,add_special_tokens=False) for word in (color,color+'色')]
               for color in prior.COLORS}
    if any(len(ids)!=1 for forms in choices.values() for ids in forms):
        raise ValueError('answer boundary changed')
    choices = {color:[ids[0] for ids in forms] for color,forms in choices.items()}
    output = []
    for s, split in enumerate(PANELS):
        for c, contrast in enumerate(source.CONTRASTS):
            for i in range(FAMILIES):
                code = 962000+s*10000+c*1000+i
                family = f'clm-{split}-{contrast}-{i:03d}'
                notes = random.Random(SEED+code).sample(prior.NOTES,len(prior.NOTES))
                early,length = bool(i//2%2),('standard','extended')[i//4%2]
                target, colors = i%2,prior.COLORS[::(-1 if i//8%2 else 1)]
                pair = []
                for arm in range(2):
                    ref = target ^ arm if c else target
                    assigned = colors[::-1] if not c and arm else colors
                    row = prior.prompt_for(tokenizer,code,ref,assigned,notes,length,'dispatch' if s else 'register',early)
                    if s:
                        lines = row['input'].splitlines()
                        lines[-1] = f"这份登记里，编号 {row['labels'][ref]} 的箱子标了什么颜色？只写颜色，不写说明。"
                        text = '\n'.join(lines)
                        prompt = tokenizer.apply_chat_template([{'role':'user','content':text}],tokenize=False,
                                                              add_generation_prompt=True,enable_thinking=False)
                        ids = tokenizer.encode(prompt,add_special_tokens=False)
                        edge = max(row['token']['regions']['record1'])+1
                        if ids[:edge]!=row['token']['ids'][:edge]:
                            raise ValueError('query wording changed the archive prefix')
                        row.update(input=text,prompt=prompt)
                        row['token'].update(ids=ids,read=len(ids)-1)
                    if not 480<=len(row['token']['ids'])<=PAD-6:
                        raise ValueError(f'token range: {family}')
                    row.update(case_id=f'{family}-{arm}',family_id=family,split=split,contrast=contrast,
                               arm=arm,target=ref,assigned=list(assigned),choices=choices,expected=assigned[ref],
                               length=length,early=early)
                    pair.append(row)
                if not c:
                    prior.validate_pair(pair)
                else:
                    a,b = (row['token'] for row in pair)
                    changed = [j for j,(x,y) in enumerate(zip(a['ids'],b['ids'],strict=True)) if x!=y]
                    if (not changed or min(changed)<=max(a['regions']['record1'])
                            or a['regions']!=b['regions'] or a['slots']!=b['slots'] or pair[0]['expected']==pair[1]['expected']):
                        raise ValueError('query control is not isolated')
                output.extend(pair)
    return output


def discovery():
    old = previous.load_lines(PARENT/'questions.jsonl')
    picked = []
    diagnostic = FLIP.rsplit('-',1)[0]
    for split in previous.COHORTS:
        for contrast in source.CONTRASTS:
            panel = f'{split}-{contrast}'
            families = defaultdict(list)
            for row in old:
                if row['split']==split and row['contrast']==contrast and row['family_id']!=diagnostic:
                    families[(row['length'],row['early'])].append(row)
            for key,rows in sorted(families.items()):
                # Two entire, fixed families per position/length stratum.
                picked.extend({**row,'study_split':'discovery','parent_panel':panel} for row in rows[:4])
    picked.extend({**row,'study_split':'diagnostic','parent_panel':f"{row['split']}-{row['contrast']}"}
                  for row in old if row['family_id']==diagnostic)
    if len(picked)!=66:
        raise ValueError('frozen discovery and flip replay sizes differ')
    return picked


def partial_artifacts():
    proof=read(PARTIAL/'server-receipt.json')
    if not proof['readback_verified']:
        raise ValueError('incomplete run artifacts have not been read back')
    entries={e['name']:e['sha256'] for e in proof['artifacts']}
    files={name:file_sha(PARTIAL/name) for name in
           ('candidate.json','questions.jsonl','case_results.jsonl','output.log','discovery-field.npz','diagnostic-field.npz')}
    if any(entries.get(name)!=sha for name,sha in files.items()):
        raise ValueError('partial run artifact mismatch')
    return dict(id=proof['run_id'],receipt=proof['receipt_sha256'],files=files)


def prepare():
    from transformers import AutoTokenizer

    checked_dir(OUT,5*2**30,operation='B32 后的 MLP 选词验证')
    receipt,files = parent()
    tokenizer = AutoTokenizer.from_pretrained(prior.MODEL,local_files_only=True)
    new = [{**r,'study_split':r['split']} for r in build_new(tokenizer)]
    old = previous.load_lines(PARENT/'questions.jsonl')
    if {digest(r['token']['ids']) for r in new} & {digest(r['token']['ids']) for r in old}:
        raise ValueError('new families overlap a seen input')
    resume=partial_artifacts()
    rows = discovery()+new
    old_questions=previous.load_lines(PARTIAL/'questions.jsonl')
    if [r|{k:old_row[k] for k in ('length','early') if k in old_row}
        for r,old_row in zip(rows,old_questions,strict=True)]!=[
        r|{k:new_row[k] for k in ('length','early') if k not in r}
        for r,new_row in zip(old_questions,rows,strict=True)]:
        raise ValueError('repair changed fields beyond the missing length and location metadata')
    questions = OUT/'questions.jsonl'
    prior.jsonl(questions,rows)
    sha,code = file_sha(questions),versions()
    rules = dict(layers=list(LAYERS),source=[SOURCE,HEAD],cohort_families=FAMILIES*2,
         candidate_count=PAIR_CAP,gradient_steps=8,source_files=code,reference=receipt['run_id'],
         parent_receipt=receipt['receipt_sha256'],parent_files=files,diagnostic_case=FLIP,
         margins_numerical_tol=.20,relative_reconstruction_tol=.015,dose_range=[.9,1.1],
         natural_behavior=.75,min_effect=.10,min_eligible=.75,
        native_arms=ARMS,followup_arms=GATES,partial=resume)
    plan = dict(schema='research_test_plan.v1',kind='real',title='长档案红蓝选词：B32 后原生 MLP 写入、梯度和恢复',
        objective='定位 B32 后影响颜色分差的注意力与 MLP 更新，并检验少量 MLP 单元及其门控和值投影。',
        principle='已见题用已归档的 B32 末位残差差精确回放。发现集将逐块写入差投影到干净输出梯度，从 B32–B39 冻结一个注意力块、一个 MLP 块和其 16 个单元。新题原生改读，同位实际等幅对照与恢复分开检验。',
        hypothesis='少量 MLP 单元的原生恢复会在两个独立留出上提高选中色分差，超出同位等幅对照。自然首词和翻转单列。',
        alternatives='注意力或残差绕行、分布在更多 MLP 单元、归一化或非线性、实验动作引起的替代补偿、个别词形。',
        criteria='父档案回放的清洁与改读分差最大偏差≤0.20，首词一致。新句式四个长度和位置格按原75%行为门，数值差≤0.20、末位分区重建 P95≤1.5%。用发现集家族等权净损失最大选一个块，块内按平均原生单元激活差×下游干净读出梯度选16项。新家族固定位置恢复，至少75%家族两侧实际 post-O 或 post-MLP 剂量比0.90–1.10，恢复相对等幅的原生分差均值≥0.10 logit 且独立家族95%区间下界>0。仅在两面板通过组恢复后继续 G 与 U 单独恢复。逐块分差归因、符号差、干净/RMS积分近似及已见首词翻转个例单列。',
        domains=['KN'],family_ids=['long-context-color-binding','source-selection','residual-bypass','native-mlp-readout','late-mlp-write'],
        dataset=dict(id='color-late-mlp-14b',revision='2',case_count=len(rows),content_sha256=sha,questions_file_sha256=sha,
            split_manifest_sha256=digest([(r['family_id'],r['study_split']) for r in rows]),
            exposure='64 reused discovery views and one reused 2-view diagnostic; 128 holdout views; confirm attempted before scoring and no logits persisted in revision 1'),
        acquisition=dict(model_id='Qwen3-14B',model_snapshot=prior.SNAPSHOT,precision='native BF16; differences and output gradients in FP32',
            tokenizer_sha256=file_sha(prior.MODEL/'tokenizer.json'),questions_file_sha256=sha,inputs_sha256=digest([r['token']['ids'] for r in rows]),
            code_sha256=digest(code),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),seed=SEED,
            generation=dict(batch=BATCH,padding=PAD,steps=6,script_args=['collect']),
            capture=dict(layers=list(LAYERS),readouts=['last prompt token'],
                         boundary='native pre/post attention, MLP activation, individual contributions and final readout')),
        analysis=dict(method_version=METHOD,selection=rules,code_sha256=digest(code),scoring_sha256=digest(rules),
                      required_artifact_roles=['questions','case_results','results','native_field']),
        entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'])
    validate_plan(plan)
    save(OUT/'plan.json',plan)
    print(json.dumps(dict(cases=len(rows),plan_sha256=digest(plan)),ensure_ascii=False),flush=True)


def saved_mid():
    cached = {}
    for split in previous.COHORTS:
        for contrast in source.CONTRASTS:
            panel=f'{split}-{contrast}'
            with np.load(PARENT/f'{panel}-field.npz',allow_pickle=False) as pack:
                for i,key in enumerate(pack['case_ids'].tolist()):
                    cached[key] = pack['mid_delta'][i].copy()
    return cached


def paths_for(layer, selection, followup):
    if not selection:
        return []
    attn,mlp = selection['attention'],selection['mlp']
    sites = {'attn':attn,'whole':mlp,'group':mlp,'gate':mlp,'up':mlp}
    candidates = GATES if followup else ARMS
    return [arm for arm in candidates if sites[arm]==layer]


def attention(model, layer, panel, x, site, edit=False):
    q,k,v = model.qkv(layer,x,[angle.cuda() for angle in panel['angles']])
    heads = model.attention(layer,q,k,v,panel['mask'].cuda())
    if edit:
        delta,_,_,error = source.source_edits(model,panel,site,q,k,v,heads[site][:,HEAD])
        panel['trace']['source_error'] = previous.cpu(error)
        changed = heads[site].clone()
        changed[:,HEAD] = (changed[:,HEAD].float()+delta).to(changed.dtype)
        route = heads.index_put(site,changed)
        route_write = layer.self_attn.o_proj(route.reshape(*x.shape[:-1],model.width).contiguous())
        panel['trace']['route_post'] = (x+route_write)[site]
    write = layer.self_attn.o_proj(heads.reshape(*x.shape[:-1],model.width).contiguous())
    return x+write,write


def step(model, layer, panel, block, frozen, diagnostic, followup):
    t = model.t
    clean_x = panel['x'].cuda()
    where = (t.arange(len(clean_x),device=clean_x.device),panel['c'].cuda())
    observed = panel['trace']
    queries = panel['queries']
    clean_post,clean_attention = attention(model,layer,panel,clean_x,where,block==SOURCE and panel['replay'] is None)
    clean_g,clean_u,clean_a = previous.mlp(layer,clean_post)
    clean_write = layer.mlp.down_proj(clean_a)
    clean_end = clean_post+clean_write
    panel['x'] = clean_end.cpu()
    if panel['replay'] is None and block==SOURCE:
        route_value = observed.pop('route_post')
        route_post = clean_post.index_put(where,route_value)
        route_end = route_post+layer.mlp.down_proj(previous.mlp(layer,route_post)[2])
        queries['route'] = route_end[where].cpu()
        return
    if panel['replay'] is not None and block==LAYERS[0]:
        change = t.as_tensor(panel['replay'],device=clean_x.device)
        queries['route'] = (clean_x[where].float()+change).to(clean_x.dtype).cpu()
    if 'route' not in queries:
        return
    if block==LAYERS[0]:
        observed['input_shift'] = previous.cpu(queries['route'].cuda().float()-clean_x[where].float())

    route = None
    for arm in list(queries):
        x = clean_x.index_put(where,queries[arm].cuda())
        post,_ = attention(model,layer,panel,x,where)
        g,u,a = previous.mlp(layer,post)
        w = layer.mlp.down_proj(a)
        y = post+w
        queries[arm] = y[where].cpu()
        if arm=='route':
            route=(x,post,g,u,a,w,y)
    if block not in LAYERS:
        return

    x,post,g,u,a,w,y = route
    i = block-LAYERS[0]
    delta_attn = (post[where].float()-x[where].float())-(clean_post[where].float()-clean_x[where].float())
    delta_mlp = (y[where].float()-post[where].float())-(clean_end[where].float()-clean_post[where].float())
    observed['writes'][i] = np.stack((previous.cpu(delta_attn),previous.cpu(delta_mlp)),axis=1)
    if frozen is None and not diagnostic:
        observed['unit_delta'][i] = previous.cpu(a[where].float()-clean_a[where].float())
    if frozen is not None and block==frozen['mlp']:
        units = frozen['units']
        observed['unit_clean'] = previous.cpu(t.stack([v[where][:,units] for v in (clean_g,clean_u,clean_a)],dim=1))
        observed['unit_route'] = previous.cpu(t.stack([v[where][:,units] for v in (g,u,a)],dim=1))
    enabled = [f'B{block}_{kind}' for kind in ('attn','whole')] if diagnostic else paths_for(block,frozen,followup)
    for name in enabled:
        kind = name.split('_')[-1]
        if kind=='attn':
            restored_post = x[where]+clean_attention[where]
            full = post.index_put(where,restored_post)
            restored = (full+layer.mlp.down_proj(previous.mlp(layer,full)[2]))[where]
        elif kind=='whole':
            restored = (post[where]+clean_write[where])
        else:
            edited = a[where].clone()
            u_site = (clean_u if kind in ('group','up') else u)[where][:,units]
            g_site = (clean_g if kind in ('group','gate') else g)[where][:,units]
            edited[:,units] = layer.mlp.act_fn(g_site)*u_site
            restored = (post+layer.mlp.down_proj(a.index_put(where,edited)))[where]
        native_y = y[where]
        delta = restored.float()-native_y.float()
        control = source.rotated(native_y,delta)
        queries[name],queries[name+'_control'] = restored.cpu(),control.cpu()
        observed['dose_'+name] = previous.cpu(t.stack((delta.norm(dim=1),(control.float()-native_y.float()).norm(dim=1)),dim=-1))


def output_grads(model, rows, clean, route):
    t = model.t
    choices = [[*row['choices'][row['expected']],*row['choices'][next(c for c in row['choices'] if c!=row['expected'])]]
               for row in rows]
    ids = t.as_tensor(choices,device=clean.device)
    weights = model.model.lm_head.weight[ids].float()*model.decoder.norm.weight.float()[None,None]
    eps = model.decoder.norm.variance_epsilon

    def forward(x):
        z=t.einsum('bkd,bd->bk',weights,x)/(x.square().mean(-1,keepdim=True)+eps).sqrt()
        return z[:,:2].logsumexp(-1)-z[:,2:].logsumexp(-1)

    def gradient(x):
        with t.enable_grad():
            x = x.clone().detach().requires_grad_(True)
            return t.autograd.grad(forward(x).sum(),x)[0].detach()

    a,b = clean.float(),route.float()
    estimated = sum(gradient(a+(b-a)*(i+.5)/8) for i in range(8))/8
    return gradient(a),estimated,previous.cpu(forward(b)-forward(a))


def trace(model, rows, archived=None, frozen=None, diagnostic=False, followup=False):
    groups = []
    for chunk, part in enumerate(batched(rows,CHUNK)):
        started = time.monotonic()
        packets = [previous.source.packet(model,group,PAD)|dict(trace=dict(writes={},unit_delta={}),queries={},
                    replay=np.stack([archived[r['case_id']] for r in group]) if archived else None)
                   for group in batched(part,BATCH)]
        for b in range(len(model.layers)):
            if b%5==0:
                label = 'factor' if followup else 'diagnostic' if diagnostic else 'native recovery' if frozen else 'gradient scan'
                prior.progress(f'{label} chunk {chunk+1}',b,len(model.layers),started,model)
            with model.block(b) as layer:
                for packet in packets:
                    step(model,layer,packet,b,frozen,diagnostic,followup)
        unit_inputs, result = [],[]
        for packet in packets:
            clean = prior.select_site(packet['x'],packet['c']).cuda()
            queries = {'clean':clean,**{k:q.cuda() for k,q in packet['queries'].items()}}
            actual = {arm:previous.cpu(model.logits(q)) for arm,q in queries.items()}
            margin = {arm:source.get_margins(logits,packet['rows']) for arm,logits in actual.items()}
            grad,ig,fp32loss = output_grads(model,packet['rows'],clean,queries['route'])
            data = packet['trace']
            writes = np.stack([data['writes'][i] for i in range(len(LAYERS))],axis=1)
            delta = previous.cpu(queries['route'].float()-clean.float())
            initial = data['input_shift']
            exact = initial+writes.sum(axis=(1,2))
            ig_cpu = previous.cpu(ig)
            grad_cpu = previous.cpu(grad)
            projected = np.einsum('bd,blkd->blk',ig_cpu,writes)
            record = dict(rows=packet['rows'],margin=margin,top1={arm:z.argmax(1) for arm,z in actual.items()},
                          initial=initial,writes=writes,final_delta=delta,additive_error=np.linalg.norm(delta-exact,axis=1),
                          scores=projected,initial_score=(ig_cpu*initial).sum(1),float32_change=fp32loss,
                          linear_scores=np.einsum('bd,blkd->blk',grad_cpu,writes),**{k:v for k,v in data.items()
                          if k.startswith(('unit_clean','unit_route','dose_','source_error'))})
            if data['unit_delta']:
                record['unit_scores'] = {}
                unit_inputs.append((record,data['unit_delta'],grad))
            result.append(record)
        for i,b in enumerate(LAYERS):
            if not unit_inputs:
                break
            with model.block(b) as layer:
                weight = layer.mlp.down_proj.weight
                for record,difference,grad in unit_inputs:
                    # The gradient only spans the final native readout. It is a proposal score.
                    projected = previous.cpu(grad @ weight.float())
                    record['unit_scores'][str(b)] = difference[i]*projected
        groups.extend(result)
    return source.combine(groups)


def select(scan):
    losses = -scan['linear_scores'].reshape(-1,2,len(LAYERS),2).mean(axis=(0,1))
    attn,mlp = [LAYERS[int(np.argmax(losses[:,kind]))] for kind in (0,1)]
    candidates = -scan['unit_scores'][str(mlp)].mean(0)
    units = np.argsort(-candidates,kind='stable')[:PAIR_CAP].tolist()
    return dict(attention=attn,mlp=mlp,units=units,mean_layer_losses=losses.tolist(),
                signed_unit_scores=[float(candidates[i]) for i in units])


def summarize(data):
    discrepancy = data['scores'].sum(axis=(1,2))+data['initial_score']-data['float32_change']
    native = data['margin']['route']-data['margin']['clean']
    return dict(cases=len(native),max_additive=float(data['additive_error'].max()),
                line_integral_p95=float(np.quantile(np.abs(discrepancy),.95)),
                native_minus_fp32_p95=float(np.quantile(np.abs(native-data['float32_change']),.95)),
                first_changes=int((data['top1']['route']!=data['top1']['clean']).sum()),
                component_loss=(-data['scores'].mean(axis=0)).tolist())


def effects(data, arms):
    m=data['margin']
    stats={}
    for arm in arms:
        e=previous.effect(m[arm],data['dose_'+arm],m[arm+'_control'])
        e.update(over_route=float((m[arm]-m['route']).mean()),
                 top1_recovered=int(((data['top1'][arm]==data['top1']['clean'])&
                                     (data['top1']['route']!=data['top1']['clean'])).sum()))
        stats[arm]=e
    return stats


def input_checks(data, clean, route=None):
    drift=float(np.max(np.abs(data['margin']['clean']-[r['clean'] for r in clean])))
    correct=sum(int(observed)==r['clean_top'] for observed,r in zip(data['top1']['clean'],clean,strict=True))
    result=dict(clean_drift=drift,clean_top1=correct,n=len(clean))
    passed=drift<=.20 and correct==len(clean)
    if route:
        changed=float(np.max(np.abs(data['margin']['route']-[r['route'] for r in route])))
        replay=sum(int(observed)==r['route_top'] for observed,r in zip(data['top1']['route'],route,strict=True))
        result.update(route_drift=changed,route_top1=replay)
        passed=passed and changed<=.20 and replay==len(route)
    else:
        p95=float(np.quantile(data['source_error'],.95))
        result['source_reconstruction_p95']=p95
        passed=passed and p95<=.015
    return result|dict(passed=passed)


def restore_partial(work,run,report,records,artifacts):
    seen={}
    for line in (PARTIAL/'output.log').read_text(encoding='utf8').splitlines():
        if not line.startswith('{'):
            continue
        value=json.loads(line)
        if value.get('panel') in ('discovery','diagnostic') and value.get('numeric',{}).get('passed'):
            seen[value['panel']]=value
    if set(seen)!= {'discovery','diagnostic'}:
        raise ValueError('partial numerical and attribution reports were not completed')
    for panel,value in seen.items():
        report['numerical'][panel]=value['numeric']
        report['attribution'][panel]=value['attribution']
        filename=f'{panel}-field.npz'
        shutil.copyfile(PARTIAL/filename,work/filename)
        artifacts.append(dict(path=filename,role='native_field',retention='important'))
    for row in previous.load_lines(PARTIAL/'case_results.jsonl'):
        if row['study_split'] in seen:
            records[row['case_id']]=row|dict(run_id=run,reused_run_id=row['run_id'])
    if len(records)!=66:
        raise ValueError('partial run lost measured discovery or diagnostic rows')
    frozen=read(PARTIAL/'candidate.json')
    save(work/'candidate.json',frozen)
    artifacts.append(dict(path='candidate.json',role='derived',retention='important'))
    report.update(candidate=frozen,candidate_sha256=digest(frozen),diagnostic_case=FLIP,
                  diagnostic_margins=records[FLIP]['diagnostic'],reused_partial=partial_artifacts()['id'])
    prior.jsonl(work/'case_results.jsonl',records.values())
    save(work/'artifacts.json',dict(schema='research_test_files.v1',files=artifacts))
    print(json.dumps(dict(stage='reused_verified_discovery_and_diagnostic',cases=len(records),candidate=report['candidate_sha256'])),
          flush=True)
    return frozen


def retain(work, data, panel, records, artifacts):
    columns = ('initial','writes','final_delta','scores','linear_scores','initial_score','float32_change','additive_error','unit_clean','unit_route')
    values = {name:data[name] for name in columns if name in data}
    values.update({k:v for k,v in data.items() if k.startswith('dose_')})
    filename=f'{panel}-field.npz'
    check_write(work,48*2**20,operation='晚层 MLP 原生写入及干预分片')
    np.savez_compressed(work/filename,case_ids=[row['case_id'] for row in data['rows']],**values)
    artifacts.append(dict(path=filename,role='native_field',retention='important'))
    for i,row in enumerate(data['rows']):
        rec=records[row['case_id']]
        rec[panel]=dict(file=filename,row=i,margin={k:float(v[i]) for k,v in data['margin'].items()},
            top1={k:int(v[i]) for k,v in data['top1'].items()})
    save(work/'artifacts.json',dict(schema='research_test_files.v1',files=artifacts))
    prior.jsonl(work/'case_results.jsonl',records.values())


def collect():
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease

    questions,work=Path(os.environ['AI2050_TEST_QUESTIONS']),Path(os.environ['AI2050_TEST_WORK_DIR'])
    plan,preflight,review=[read(questions.parent/name) for name in ('protocol.json','preflight.json','review.json')]
    rules=plan['analysis']['selection']
    receipt,files=parent()
    if (not review.get('server_run_id') or not preflight.get('preflight_id') or preflight['plan_sha256']!=digest(plan)
            or rules['source_files']!=versions() or rules['parent_files']!=files or rules['parent_receipt']!=receipt['receipt_sha256']
            or rules['partial']!=partial_artifacts()
            or file_sha(questions)!=plan['dataset']['questions_file_sha256']):
        raise ValueError('frozen execution or parent identity differs')
    prior.checked_model_snapshot()
    inputs=previous.load_lines(questions)
    run=review['server_run_id']
    report=dict(run_id=run,state='started',reference=receipt['run_id'],numerical={},behavior={},attribution={},causal={},factor={})
    records,artifacts,heldout={},[],{}
    with ZipFile(work/'research-scripts.zip','x',compression=ZIP_DEFLATED) as pack:
        for name in versions():
            pack.write(ROOT/name,name)
    artifacts.append(dict(path='research-scripts.zip',role='script',retention='core'))
    save(work/'artifacts.json',dict(schema='research_test_files.v1',files=artifacts))
    frozen=restore_partial(work,run,report,records,artifacts)
    with GpuLease():
        model=Engine()
        model.model.requires_grad_(False)
        try:
            with model.t.no_grad():
                for panel in PANELS:
                    rows=[r for r in inputs if r['study_split']==panel]
                    started=time.monotonic()
                    packets=source.panels_for(model,rows,started,False)
                    scored=[r for packet in packets for r in prior.score(packet['rows'],packet['logits'],model.tok,run)]
                    del packets
                    source.generation(model,rows,scored,started)
                    records.update((r['case_id'],r|dict(study_split=panel)) for r in scored)
                    prior.jsonl(work/'case_results.jsonl',records.values())
                    gates={contrast:prior.gate([r for r,q in zip(scored,rows,strict=True) if q['contrast']==contrast])
                           for contrast in source.CONTRASTS}
                    behavior=dict(gates=gates,passed=all(v['passed'] for v in gates.values()),
                                  n=len(scored),free_correct=sum(r['free_correct'] for r in scored))
                    report['behavior'][panel]=behavior
                    print(json.dumps(dict(panel=panel,behavior=behavior)),flush=True)
                    if not behavior['passed']:
                        continue
                    data=trace(model,rows,frozen=frozen)
                    clean=[dict(clean=r['signed_margin'],clean_top=r['actual_token_id']) for r in scored]
                    numeric=input_checks(data,clean)
                    report['numerical'][panel]=numeric
                    report['attribution'][panel]=summarize(data)
                    retain(work,data,panel,records,artifacts)
                    if numeric['passed']:
                        report['causal'][panel]=effects(data,ARMS)
                        heldout[panel]=rows
                    print(json.dumps(dict(panel=panel,numeric=numeric,causal=report['causal'].get(panel)),ensure_ascii=False),flush=True)
                passed=all(report['causal'].get(key,{}).get('group',{}).get('passed') for key in PANELS)
                if passed:
                    print('Frozen group passes on both panels; begin gate/up follow-up',flush=True)
                    for panel,rows in heldout.items():
                        data=trace(model,rows,frozen=frozen,followup=True)
                        before=[records[r['case_id']][panel] for r in rows]
                        clean=[r['margin']|{k+'_top':v for k,v in r['top1'].items()} for r in before]
                        numeric=input_checks(data,clean,clean)
                        report['factor'][panel]=dict(numerical=numeric,effects=effects(data,GATES) if numeric['passed'] else {})
                        retain(work,data,'factor-'+panel,records,artifacts)
                        print(json.dumps(dict(panel=panel,factor=report['factor'][panel]),ensure_ascii=False),flush=True)
                report['state']='factor_test_finished' if passed else 'group_recovery_gate_not_passed'
        finally:
            model.close()
    save(work/'conclusion.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:
        prepare()
    elif sys.argv[1:]==['collect']:
        collect()
    else:
        raise SystemExit('usage: color_late_mlp.py prepare|collect')
