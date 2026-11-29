"""Frozen red/blue source-write to B36 test in Qwen3-14B."""

from itertools import batched
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
SCRIPT = ROOT/'tests/glm5/color_source_receiver.py'
sys.path[:0] = [str(ROOT), str(SCRIPT.parent)]

import color_atlas_gradient as prior
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity, save
from kv_length_shape import packet
from long_color_binding import fit, predict, text_features, decode
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan

OUT = ROOT/'tests/glm5/result/color_source_receiver_14b_v1'
LOCAL = ROOT/'tests/glm5/result/long_color_binding_14b_v1/run-storage/scratch/routine/run-p9ydtqc5'
RECEIPT = ROOT/'tests/glm5/result/color_atlas_mlp_causal_14b_v2/phase-readback.json'
REFERENCE = ROOT/'tests/glm5/result/color_atlas_mlp_causal_14b_v2/run-storage/scratch/routine/run-wf0sthcy/conclusion.json'
SEED = 31120911
SOURCE, HEAD, RECEIVER = 26, 36, 36
PAD, BATCH, CHUNK = 736, 4, 32
SPLITS = {'discovery': 24, 'confirm': 32, 'heldout_frame': 32}
CONTRASTS = ('color_swap', 'query_swap')
MIN_EFFECT = .10
POSITIONS = ('source color', 'source record', 'last prompt token')


def read(path):
    return json.loads(path.read_bytes())


def sources():
    return prior.sources() | {str(p.relative_to(ROOT)).replace('\\','/'): file_sha(p) for p in (SCRIPT,)}


def material(tokenizer):
    colors = prior.COLORS
    tokens = {color: [tokenizer.encode(form, add_special_tokens=False) for form in (color, color+'色')]
              for color in colors}
    if any(len(ids) != 1 for forms in tokens.values() for ids in forms) or len({ids[0] for forms in tokens.values() for ids in forms}) != 4:
        raise ValueError('Frozen answer groups must be distinct single tokens')
    choices = {color: [ids[0] for ids in forms] for color, forms in tokens.items()}
    rows = []
    for s, (split, n) in enumerate(SPLITS.items()):
        for c, contrast in enumerate(CONTRASTS):
            for i in range(n):
                code = 920000+s*10000+c*1000+i
                family = f'csr-{split}-{contrast}-{i:03d}'
                notes = random.Random(SEED+code).sample(prior.NOTES,len(prior.NOTES))
                early, length = bool(i//2%2), ('standard','extended')[i//4%2]
                target, assigned = i%2, colors[::(-1 if i//8%2 else 1)]
                pair = []
                for arm in range(2):
                    referent = target ^ arm if c else target
                    values = assigned[::-1] if not c and arm else assigned
                    row = prior.prompt_for(tokenizer,code,referent,values,notes,length,'dispatch' if s==2 else 'register',early)
                    if s==2:
                        lines = row['input'].splitlines()
                        lines[-1] = f"请核对编号 {row['labels'][referent]} 的外壳颜色。只写颜色，不写说明。"
                        prompt = tokenizer.apply_chat_template([{'role':'user','content':'\n'.join(lines)}],tokenize=False,
                                                               add_generation_prompt=True,enable_thinking=False)
                        ids = tokenizer.encode(prompt,add_special_tokens=False)
                        assert ids[:max(row['token']['regions']['record1'])+1] == row['token']['ids'][:max(row['token']['regions']['record1'])+1]
                        row.update(input='\n'.join(lines),prompt=prompt)
                        row['token'].update(ids=ids,read=len(ids)-1)
                    if not 480 <= len(row['token']['ids']) <= PAD-6:
                        raise ValueError(f'token budget at {family}')
                    row.update(case_id=f'{family}-{arm}',family_id=family,split=split,contrast=contrast,
                               arm=arm,target=referent,assigned=list(values),early=early,length=length,
                               choices=choices,expected=values[referent])
                    pair.append(row)
                if not c:
                    prior.validate_pair(pair)
                else:
                    a,b = (r['token'] for r in pair)
                    changed = [j for j,(x,y) in enumerate(zip(a['ids'],b['ids'],strict=True)) if x!=y]
                    if not changed or a['regions']!=b['regions'] or a['slots']!=b['slots'] or min(changed)<=max(a['regions']['record1']) or pair[0]['expected']==pair[1]['expected']:
                        raise ValueError(f'query swap modified source or failed to change expected answer: {family}')
                rows.extend(pair)
    return rows


def prepare():
    from transformers import AutoTokenizer

    checked_dir(OUT,5*2**30,operation='来源到 B36 的留出和干预')
    report = read(REFERENCE)
    proof = next(s for s in read(RECEIPT)['verified_runs'] if s['run']==report['run_id'])
    if report['state']!='causal_supported' or proof['state']!='causal_supported' or len(report['candidate'])!=8:
        raise ValueError('missing validated B36 receiver')
    rows = material(AutoTokenizer.from_pretrained(prior.MODEL,local_files_only=True))
    questions = OUT/'questions.jsonl'
    prior.jsonl(questions,rows)
    inputs, code = file_sha(questions), sources()
    rules = {'prior_run':report['run_id'],'prior_receipt':proof['receipt'],'candidate':report['candidate'],
             'source':[SOURCE,HEAD],'negative_prior':'B29/H10 gradient prediction failed; not reselected',
             'splits_per_contrast':SPLITS,'source_files':code,'dose_range':[.90,1.10],
             'eligible_family_fraction':.75,'min_shift':MIN_EFFECT,'prediction_gain':.02,
             'numeric_bound':.20,'generation_limit':6,'ridge_random_seed':SEED}
    plan = {'schema':'research_test_plan.v1','kind':'real','title':'长档案红蓝绑定：来源写入预测和 B36 原生救援',
            'objective':'检验 B26/H36 目标记录写入改变后，是否通过预先指定的 B36 八单元改变首预测位分差。',
            'principle':'查询换指和颜色互换独立配对；固定 Value 改区域路由，固定路由换颜色位置 Value。预测两类留出上的分差损失与 B36 激活变化。',
            'hypothesis':'目标区转向竞争区引起可预测的 B36 响应及分差下降，且恢复同题 B36 原值优于同位等幅恢复对照。',
            'alternatives':'同位残差扰动、题面和位置先验、相同幅值的非目标写入、题末重读、下游旁路或补偿。',
            'criteria':'四个长度位置格按原75%行为门；自由生成另记。两种对照各自在两套留出上，分差和八维激活预测均须胜过词面加剂量与等维随机残差基线2%，配对区间下界大于0。过门后才执行救援；两类材料的实际剂量、等幅对照及同题恢复分别报告。',
            'domains':['KN'],'family_ids':['context-color-binding','long-context-color-binding','source-selection','native-mlp-readout'],
            'dataset':{'id':'color-source-receiver-14b','revision':'1','case_count':len(rows),'content_sha256':inputs,
                       'questions_file_sha256':inputs,'split_manifest_sha256':digest([(r['family_id'],r['split']) for r in rows]),
                       'exposure':'independent numbered families and one independent query frame; archived observations only for calibration'},
            'acquisition':{'model_id':'Qwen3-14B','model_snapshot':prior.SNAPSHOT,'precision':'native BF16; FP32 regional reconstruction',
                           'tokenizer_sha256':file_sha(prior.MODEL/'tokenizer.json'),'questions_file_sha256':inputs,
                           'inputs_sha256':digest([r['token']['ids'] for r in rows]),'code_sha256':digest(code),
                           'entrypoint_sha256':file_sha(SCRIPT),'seed':SEED,'environment_sha256':digest(runtime_identity()),
                           'generation':{'steps':6,'batch':BATCH,'padding':PAD,'script_args':['collect']},
                           'capture':{'layers':[SOURCE,RECEIVER],'readouts':list(POSITIONS),
                                      'boundary':'query head pre-O; actual residual write; B36 native G/U/A and next-token logits'}},
            'analysis':{'method_version':'color-source-receiver.v1','selection':rules,'code_sha256':digest(code),
                        'scoring_sha256':digest(rules),'required_artifact_roles':['questions','protocol','case_results','results','native_field']},
            'entrypoint_sha256':file_sha(SCRIPT),'execution_args':['collect']}
    validate_plan(plan)
    save(OUT/'plan.json',plan)
    print(json.dumps({'views':len(rows),'plan_sha256':digest(plan),'receiver':report['candidate']},ensure_ascii=False),flush=True)


def panels_for(model, rows, started, capture):
    panels = [packet(model, group, PAD) for group in batched(rows,BATCH)]
    for p in panels:
        p['layers'] = {}
    for j in range(len(model.layers)):
        if j%5==0:
            prior.progress('native capture' if capture else 'behavior forward',j,len(model.layers),started,model)
        with model.block(j) as layer:
            for p in panels:
                x = p['x'].cuda()
                q,k,v = model.qkv(layer,x,[a.cuda() for a in p['angles']])
                if capture and j>=SOURCE:
                    p['layers'][j] = p['x']
                p['x'] = model.residual(layer,x,model.attention(layer,q,k,v,p['mask'].cuda())).cpu()
    for p in panels:
        p['logits'] = model.logits(prior.select_site(p.pop('x'),p['c']).cuda()).float().cpu().numpy()
    return panels


def source_edits(model, panel, site, q, k, v, head):
    t = model.t
    b, query = site
    kv = HEAD//model.groups
    values = v[:,kv].float()
    alpha = ((q[b,HEAD,query].float()[:,None]*k[:,kv].float()).sum(-1)*128**-.5)
    alpha = alpha.masked_fill(~panel['mask'].cuda()[b,0,query],-t.inf).softmax(-1)
    changes, value_changes, masses = [], [], []
    reconstruction = (alpha[:,:,None]*values).sum(1)
    for i,row in enumerate(panel['rows']):
        target = row['target']
        regions = row['token']['regions']
        indexes = [regions[f'record{r}'] for r in (target,1-target)]
        weighted = [alpha[i,j]@values[i,j] for j in indexes]
        mt, mf = [alpha[i,j].sum() for j in indexes]
        changes.append(mt*weighted[1]/mf.clamp_min(1e-8)-weighted[0])
        slots = row['token']['slots']
        value_changes.append(alpha[i,slots[target]]*(values[i,slots[1-target]]-values[i,slots[target]]))
        masses.append(t.stack([mt,mf]))
    err = (reconstruction-head.float()).norm(dim=1)/head.float().norm(dim=1).clamp_min(1e-6)
    return t.stack(changes),t.stack(value_changes),t.stack(masses),err


def rotated(base, diff):
    width = base.shape[-1]
    signs = base.new_tensor(1-2*(np.arange(width)%2))
    return (base.float()+diff.roll(137,dims=-1)*signs.float()).to(base.dtype)


def native_step(model, layer, panel, j, query, arm, units, trace):
    t = model.t
    site = (t.arange(len(query),device=query.device), panel['c'].cuda())
    x = panel['layers'][j].cuda().index_put(site, query)
    q,k,v = model.qkv(layer,x,[a.cuda() for a in panel['angles']])
    heads = model.attention(layer,q,k,v,panel['mask'].cuda())
    if j==SOURCE and arm=='clean':
        route,value,mass,error = source_edits(model,panel,site,q,k,v,heads[site][:,HEAD])
        trace.update(route=route,value=value,mass=mass.cpu().numpy(),reconstruction=error.cpu().numpy())
    if j==SOURCE and arm in ('route','value'):
        h = heads[site].clone()
        h[:,HEAD] = (h[:,HEAD].float()+trace[arm]).to(h.dtype)
        heads = heads.index_put(site,h)
    post = x+layer.self_attn.o_proj(heads.reshape(*x.shape[:-1],model.width).contiguous())
    if j==SOURCE:
        if arm=='clean':
            trace['source_post'] = post[site]
        elif arm=='route':
            trace['delta'] = post[site].float()-trace['source_post'].float()
        elif arm=='matched':
            post = post.index_put(site,rotated(trace['source_post'],trace['delta']))
            trace['control_dose'] = (post[site].float()-trace['source_post'].float()).norm(dim=1).cpu().numpy()
    normalized = layer.post_attention_layernorm(post)
    g,u = layer.mlp.gate_proj(normalized),layer.mlp.up_proj(normalized)
    a = layer.mlp.act_fn(g)*u
    if j==RECEIVER:
        trace['receiver'][arm] = t.stack([field[site][:,units] for field in (g,u,a)],dim=1).float().cpu().numpy()
        if arm=='restore':
            edits = a[site].clone()
            edits[:,units] = t.as_tensor(trace['receiver']['clean'][:,2],device=a.device,dtype=a.dtype)
            a = a.index_put(site,edits)
    output = post+layer.mlp.down_proj(a)
    if j==RECEIVER and arm=='restore':
        trace['restore_delta'] = output[site].float()-trace['blocked_post'].float()
    elif j==RECEIVER and arm=='route' and trace.get('rescue'):
        trace['blocked_post'] = output[site]
    elif j==RECEIVER and arm=='rescue_control':
        output = output.index_put(site,rotated(trace['blocked_post'],trace['restore_delta']))
        trace['rescue_dose'] = t.stack([trace['restore_delta'].norm(dim=1),
                                      (output[site].float()-trace['blocked_post'].float()).norm(dim=1)],dim=1).cpu().numpy()
    return output[site].cpu()


def measure(model, rows, units, started, rescue=False):
    variants = ['clean','route','matched'] + (['restore','rescue_control'] if rescue else ['value'])
    parts = []
    for part, group in enumerate(batched(rows,CHUNK)):
        panels = panels_for(model,group,started,True)
        for p in panels:
            p.update(trace={'receiver':{},'rescue':rescue}, queries={arm:prior.select_site(p['layers'][SOURCE],p['c']) for arm in variants})
        for j in range(SOURCE,len(model.layers)):
            if j%3==0:
                prior.progress(f'{"rescue" if rescue else "route"} chunk {part+1}', j-SOURCE,len(model.layers)-SOURCE,started,model)
            with model.block(j) as layer:
                for p in panels:
                    for arm in variants:
                        behavior = 'route' if j==SOURCE and arm in ('restore','rescue_control') else arm
                        if behavior=='route' and arm!='route':
                            p['queries'][arm] = p['queries']['route']
                            continue
                        p['queries'][arm] = native_step(model,layer,p,j,p['queries'][arm].cuda(),behavior,units,p['trace'])
                if j==SOURCE:
                    for p in panels:
                        trace = p['trace']
                        trace['delta'] = trace['delta'].cpu().numpy()
                        for field in ('route','value','source_post'):
                            trace.pop(field,None)
        for p in panels:
            logits = {arm:model.logits(q.cuda()).float().cpu().numpy() for arm,q in p['queries'].items()}
            readouts = p['trace']
            record = {'rows':p['rows'],'full_top1':p['logits'].argmax(1),'native_margin':get_margins(p['logits'],p['rows']),
                      'margin':{a:get_margins(z,p['rows']) for a,z in logits.items()},
                      'top1':{a:z.argmax(1) for a,z in logits.items()},'fields':readouts['receiver'],
                      'source':readouts['delta'],'mass':readouts['mass'],'numeric_error':readouts['reconstruction'],
                      'control_dose':readouts['control_dose']}
            if rescue:
                record['rescue_dose'] = readouts['rescue_dose']
            parts.append(record)
        del panels
    return combine(parts)


def get_margins(logits, rows):
    return np.asarray([np.logaddexp.reduce(z[r['choices'][r['expected']]]) -
                       np.logaddexp.reduce(z[r['choices'][next(c for c in r['choices'] if c!=r['expected'])]])
                       for r,z in zip(rows,logits,strict=True)])


def combine(parts):
    merged = {}
    for key in parts[0]:
        if key=='rows':
            merged[key] = [row for part in parts for row in part[key]]
        elif isinstance(parts[0][key],dict):
            merged[key] = {k:np.concatenate([p[key][k] for p in parts]) for k in parts[0][key]}
        else:
            merged[key] = np.concatenate([p[key] for p in parts])
    return merged


def numeric(panel):
    drift = float(np.max(np.abs(panel['native_margin']-panel['margin']['clean'])))
    same = int(np.sum(panel['full_top1']==panel['top1']['clean']))
    recon = float(np.quantile(panel['numeric_error'],.95))
    return {'max_margin_drift':drift,'unchanged_top1':same,'cases':len(panel['rows']),
            'region_error_p95':recon,'passed':bool(drift<=.20 and same==len(panel['rows']) and recon<=.015)}


def targets(panel):
    loss = panel['margin']['clean']-panel['margin']['route']
    receiver = panel['fields']['route'][:,2]-panel['fields']['clean'][:,2]
    return np.column_stack((loss,receiver))


def features(panel, coords, random_coords):
    source = panel['source']
    baseline = np.column_stack((text_features(panel['rows']),np.linalg.norm(source,axis=1)))
    return [baseline,np.column_stack((baseline,source[:,coords])),np.column_stack((baseline,source[:,random_coords]))]


def freeze(panel):
    # The eight receiver rows are frozen from Phase 3106. Select source write coordinates only here.
    broad = features(panel,[],[])[0]
    y = targets(panel)
    z = (y-y.mean(0))/y.std(0).clip(min=1e-6)
    residual = z-np.column_stack([predict(broad,fit(broad,col)) for col in z.T])
    x = panel['source']; standardized = (x-x.mean(0))/x.std(0).clip(min=1e-6)
    rank = np.linalg.norm(standardized.T@residual,axis=1)
    coords = np.argsort(-rank,kind='stable')[:16]
    random_coords = np.random.default_rng(SEED).choice(np.setdiff1d(np.arange(x.shape[1]),coords),len(coords),replace=False)
    models = [[fit(f,col) for col in y.T] for f in features(panel,coords,random_coords)]
    return coords,random_coords,models


def predict_results(panel, frozen):
    coords, random_coords, models = frozen
    actual = targets(panel)
    predictions = [np.column_stack([predict(f,m) for m in group]) for f,group in zip(features(panel,coords,random_coords),models,strict=True)]
    answer = {}
    for kind, columns in (('output',slice(0,1)),('B36',slice(1,None))):
        scores = np.asarray([((p[:,columns]-actual[:,columns])**2).reshape(len(actual)//2,2,-1).mean(axis=(1,2)) for p in predictions])
        means = scores.mean(axis=1)
        gains = [float(1-means[1]/max(means[i],1e-12)) for i in (0,2)]
        intervals = [prior.ci(scores[i]-scores[1]) for i in (0,2)]
        answer[kind] = {'mse':means.tolist(),'gains_vs_text_dose_and_random':gains,'paired_ci95':intervals,
                        'passed':bool(min(gains)>=.02 and min(i[0] for i in intervals)>0)}
    return answer,np.stack(predictions,axis=1)


def effects(panel, rescue):
    dose = np.linalg.norm(panel['source'],axis=1)
    ratio = panel['control_dose']/np.maximum(dose,1e-9)
    valid = ((dose>=.01)&(.90<=ratio)&(ratio<=1.10)).reshape(-1,2).all(1)
    matches = {'families':len(valid),'matched_families':int(valid.sum()),'dose_ratio_median':float(np.median(ratio))}
    if not np.any(valid):
        return matches | {'passed':False}
    margins = panel['margin']
    advantage = (margins['matched']-margins['route']).reshape(-1,2).mean(1)[valid]
    interval = prior.ci(advantage)
    a = panel['fields']['clean'][:,2]
    desired = a[np.arange(len(a))^1]-a
    direction = ((panel['fields']['route'][:,2]-a)*desired).sum(1)/np.maximum((desired**2).sum(1),1e-9)
    matches.update(route_minus_matched=float(advantage.mean()), route_ci95=interval,
                   receiver_donor_alignment=float(direction.reshape(-1,2).mean(1)[valid].mean()),
                   passed=bool(valid.mean()>=.75 and advantage.mean()>=MIN_EFFECT and interval[0]>0))
    if rescue:
        rd = panel['rescue_dose']; rr = rd[:,1]/np.maximum(rd[:,0],1e-9)
        eligible = valid & ((rd[:,0]>=.01)&(.90<=rr)&(rr<=1.10)).reshape(-1,2).all(1)
        result = (margins['restore']-margins['rescue_control']).reshape(-1,2).mean(1)[eligible]
        ri = prior.ci(result)
        matches.update(rescue_matched=int(eligible.sum()),rescue_advantage=float(result.mean()) if len(result) else None,
                       rescue_ci95=ri, passed=bool(matches['passed'] and eligible.mean()>=.75 and ri and result.mean()>=MIN_EFFECT and ri[0]>0))
    else:
        matches['value_margin_loss'] = float((margins['clean']-margins['value']).mean())
        matches['value_causal_control'] = 'unmatched descriptive contrast'
    return matches


def record_panel(panel, work, name, records, artifacts, predictions=None):
    filename=f'{name}-field.npz'
    arrays = {'case_ids':np.array([r['case_id'] for r in panel['rows']]),'source_write_delta':panel['source'],
              'source_mass':panel['mass'],'control_dose':panel['control_dose']}
    for arm,field in panel['fields'].items():
        arrays['B36_'+arm] = field
    if 'rescue_dose' in panel:
        arrays['rescue_dose'] = panel['rescue_dose']
    if predictions is not None:
        arrays['predictions'] = predictions
    np.savez(work/filename,**arrays)
    artifacts.append({'path':filename,'role':'native_field','retention':'important'})
    for i,row in enumerate(panel['rows']):
        scores = {a:float(values[i]) for a,values in panel['margin'].items()}
        top = {a:int(values[i]) for a,values in panel['top1'].items()}
        records[row['case_id']][name] = {'margin':scores,'top1':top,'file':filename,'row':i}


def generation(model, raw_rows, scored, started):
    eos = model.model.generation_config.eos_token_id
    eos = set(eos) if isinstance(eos,list) else {eos}
    remaining = []
    for row,result in zip(raw_rows,scored,strict=True):
        result['free_token_ids'] = [result['actual_token_id']]
        result['free_ended'] = result['actual_token_id'] in eos
        if not result['free_ended']:
            remaining.append((row,result))
    for step in range(1,6):
        if not remaining:
            break
        extended = [{**row,'token':{**row['token'],'ids':row['token']['ids']+result['free_token_ids']}}
                    for row,result in remaining]
        next_ids = [int(i) for p in panels_for(model,extended,started,False) for i in p['logits'].argmax(1)]
        new = []
        for (row,result),token in zip(remaining,next_ids,strict=True):
            result['free_token_ids'].append(token)
            result['free_ended'] = token in eos
            if not result['free_ended']:
                new.append((row,result))
        remaining = new
    for row,result in zip(raw_rows,scored,strict=True):
        result['free_text'] = model.tok.decode(result['free_token_ids'],skip_special_tokens=True).strip()
        result['free_correct'] = result['free_ended'] and result['free_text'] in (row['expected'],row['expected']+'色')


def collect():
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease

    path,work = Path(os.environ['AI2050_TEST_QUESTIONS']),Path(os.environ['AI2050_TEST_WORK_DIR'])
    plan,preflight,review = [read(path.parent/n) for n in ('protocol.json','preflight.json','review.json')]
    rules = plan['analysis']['selection']
    if (not review.get('server_run_id') or not preflight.get('preflight_id') or preflight.get('plan_sha256')!=digest(plan)
            or file_sha(path)!=plan['dataset']['questions_file_sha256'] or rules['source_files']!=sources()):
        raise ValueError('missing center registration or source identity changed')
    run = review['server_run_id']
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    prior.checked_model_snapshot()
    results = {'run_id':run,'behavior':{},'numeric':{},'prediction':{},'effects':{},'rescue':{},'candidate':rules['candidate']}
    records,artifacts,frozen,qualified = {},[],{},[]
    # Reuse the previous frozen discovery fields as a read-only reference, never as held-out data.
    old = next(LOCAL.glob('native-discovery-*.npz'))
    with np.load(old) as native:
        native_head_mass = native['head_mass'][:,SOURCE,HEAD]
        prior_a = decode(native['activation'][:,RECEIVER,rules['candidate']])
        results['reused_reference'] = {'native_file':old.name,'case_count':len(prior_a),
                                       'source_mass_median':np.median(native_head_mass,axis=0).tolist(),
                                       'receiver_mean':prior_a.mean(0).tolist()}
    print(json.dumps({'stage':'before_cuda_load','registered':run,'reference':results['reused_reference']},ensure_ascii=False),flush=True)
    with GpuLease():
        model = Engine()
        model.model.requires_grad_(False)
        try:
            with model.t.no_grad():
                for split in SPLITS:
                    started = time.monotonic()
                    for contrast in CONTRASTS:
                        key = f'{split}-{contrast}'
                        subset = [r for r in rows if r['split']==split and r['contrast']==contrast]
                        panels = panels_for(model,subset,started,False)
                        scored = [r for p in panels for r in prior.score(p['rows'],p['logits'],model.tok,run)]
                        del panels
                        generation(model,subset,scored,started)
                        records.update((item['case_id'],item) for item in scored)
                        results['behavior'][key] = prior.gate(scored) | {'free_correct':sum(r['free_correct'] for r in scored),'n':len(scored)}
                        print(json.dumps({'panel':key,'behavior':results['behavior'][key]},ensure_ascii=False),flush=True)
                        if not results['behavior'][key]['passed'] or (split!='discovery' and contrast not in frozen):
                            continue
                        panel = measure(model,subset,rules['candidate'],started)
                        results['numeric'][key] = numeric(panel)
                        results['effects'][key] = effects(panel,False)
                        preds = None
                        if results['numeric'][key]['passed']:
                            if split=='discovery':
                                frozen[contrast] = freeze(panel)
                                coords,random_coords,models = frozen[contrast]
                                filename=f'frozen-{contrast}.json'
                                save(work/filename,{'coordinates':coords.tolist(),'random':random_coords.tolist(),
                                     'ridge':[[[np.asarray(a).tolist() for a in m] for m in group] for group in models]})
                                artifacts.append({'path':filename,'role':'derived','retention':'important'})
                            else:
                                results['prediction'][key],preds = predict_results(panel,frozen[contrast])
                                if all(t['passed'] for t in results['prediction'][key].values()) and results['effects'][key]['passed']:
                                    qualified.append(key)
                        record_panel(panel,work,key,records,artifacts,preds)
                        print(json.dumps({'panel':key,'numeric':results['numeric'][key],'effect':results['effects'][key],
                                          'prediction':results['prediction'].get(key)},ensure_ascii=False),flush=True)
                needed = {f'{s}-{c}' for s in ('confirm','heldout_frame') for c in CONTRASTS}
                if set(qualified)==needed:
                    for key in sorted(needed):
                        subset = [r for r in rows if f"{r['split']}-{r['contrast']}"==key]
                        panel = measure(model,subset,rules['candidate'],time.monotonic(),True)
                        results['rescue'][key] = effects(panel,True) | {'numeric':numeric(panel)}
                        record_panel(panel,work,'rescue-'+key,records,artifacts)
                passed = set(results['rescue'])==needed and all(r['passed'] and r['numeric']['passed'] for r in results['rescue'].values())
                results['state'] = 'source_receiver_supported' if passed else 'red_blue_gate_not_passed'
        finally:
            model.close()
    prior.jsonl(work/'case_results.jsonl',records.values())
    save(work/'conclusion.json',results)
    save(work/'artifacts.json',{'schema':'research_test_files.v1','files':artifacts})
    print(json.dumps(results,ensure_ascii=False),flush=True)


if __name__=='__main__':
    {'prepare':prepare,'collect':collect}[sys.argv[1]]()
