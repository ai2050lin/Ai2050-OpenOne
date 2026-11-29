"""Test whether the B26 color-source edit reaches B36 by residual carry or active updates."""

from itertools import batched
import json
import os
from pathlib import Path
import random
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
ENTRY = ROOT/'tests/glm5/color_residual_bypass.py'
sys.path[:0] = [str(ROOT), str(ENTRY.parent)]

import color_source_receiver as source
from color_source_receiver import HEAD, SOURCE, RECEIVER, BATCH, CHUNK, PAD, read, prior
from deploy.storage_policy import checked_dir, check_write
from deploy.test_archive_client import runtime_identity, save
from long_color_binding import fit, predict, text_features
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan

OUT = ROOT/'tests/glm5/result/color_residual_bypass_14b_v1'
REFERENCE = source.OUT/'run-storage/scratch/routine/run-uypg3pio'
SEED = 31141103
MID = 32
N = 32
COHORTS = ('confirm', 'heldout_frame')
METHOD = 'color-residual-bypass.v1'
ARMS = ('clean', 'route', 'matched')
RESCUE = ('skip_restore', 'mlp_restore', 'joint_restore', 'skip_control', 'mlp_control', 'joint_control')


def versions():
    return source.sources() | {ENTRY.relative_to(ROOT).as_posix(): file_sha(ENTRY)}


def build_questions(tokenizer):
    rows = []
    for s, split in enumerate(COHORTS):
        for c, contrast in enumerate(source.CONTRASTS):
            for i in range(N):
                code = 940000 + s*10000 + c*1000 + i
                family = f'crb-{split}-{contrast}-{i:03d}'
                notes = random.Random(SEED+code).sample(prior.NOTES, len(prior.NOTES))
                early, length = bool(i//2%2), ('standard', 'extended')[i//4%2]
                target, assigned = i%2, prior.COLORS[::(-1 if i//8%2 else 1)]
                choices = {color: [tokenizer.encode(word, add_special_tokens=False)[0]
                            for word in (color, color+'色')] for color in assigned}
                pair = []
                for arm in range(2):
                    ref = target ^ arm if c else target
                    values = assigned[::-1] if not c and arm else assigned
                    row = prior.prompt_for(tokenizer, code, ref, values, notes, length,
                                           'dispatch' if s else 'register', early)
                    if s:
                        lines = row['input'].splitlines()
                        lines[-1] = f"请从这份记录查出编号 {row['labels'][ref]} 的箱体颜色。只写颜色，不写说明。"
                        rendered = tokenizer.apply_chat_template([{'role':'user', 'content':'\n'.join(lines)}],
                                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
                        ids = tokenizer.encode(rendered, add_special_tokens=False)
                        end = max(row['token']['regions']['record1'])+1
                        if ids[:end] != row['token']['ids'][:end]:
                            raise ValueError('new query changed source tokens')
                        row.update(input='\n'.join(lines), prompt=rendered)
                        row['token'].update(ids=ids, read=len(ids)-1)
                    if not 480 <= len(row['token']['ids']) <= PAD-6:
                        raise ValueError(f'prompt token bound: {family}')
                    row.update(case_id=f'{family}-{arm}', family_id=family, split=split, contrast=contrast,
                               arm=arm, target=ref, assigned=list(values), early=early, length=length,
                               choices=choices, expected=values[ref])
                    pair.append(row)
                if not c:
                    prior.validate_pair(pair)
                else:
                    a,b = (row['token'] for row in pair)
                    changed = [j for j,(left,right) in enumerate(zip(a['ids'], b['ids'], strict=True)) if left!=right]
                    if (not changed or min(changed)<=max(a['regions']['record1'])
                            or a['regions']!=b['regions'] or a['slots']!=b['slots'] or pair[0]['expected']==pair[1]['expected']):
                        raise ValueError(f'nonminimal query pair: {family}')
                rows.extend(pair)
    return rows


def parent_artifacts():
    receipt = read(REFERENCE/'server-receipt.json')
    if receipt['archive_state']!='server_verified' or not receipt['readback_verified']:
        raise ValueError('parent receipt was not verified')
    artifacts = {item['name']:item['sha256'] for item in receipt['artifacts']}
    names = ['questions.jsonl', 'case_results.jsonl', 'protocol.json'] + [
        f'{split}-{contrast}-field.npz' for split in source.SPLITS for contrast in source.CONTRASTS]
    for name in names:
        if artifacts.get(name)!=file_sha(REFERENCE/name):
            raise ValueError(f'parent artifact mismatch: {name}')
    return receipt, {name:artifacts[name] for name in names}


def prepare():
    from transformers import AutoTokenizer

    checked_dir(OUT, 5*2**30, operation='末位残差路径验证')
    receipt, parent = parent_artifacts()
    tokenizer = AutoTokenizer.from_pretrained(prior.MODEL, local_files_only=True)
    if any(len(tokenizer.encode(word, add_special_tokens=False))!=1
           for word in ('红','红色','蓝','蓝色')):
        raise ValueError('color answer tokenizer differs from reference')
    questions = OUT/'questions.jsonl'
    rows = build_questions(tokenizer)
    prior.jsonl(questions, rows)
    code = versions()
    sig = file_sha(questions)
    rules = {'source':[SOURCE,HEAD], 'mid':MID, 'receiver':RECEIVER, 'candidate':read(REFERENCE/'protocol.json')['analysis']['selection']['candidate'],
             'reference':receipt['run_id'], 'parent_receipt':receipt['receipt_sha256'], 'parent_files':parent, 'source_files':code,
             'families_per_panel':N, 'dose_range':[.90,1.10], 'qualified_family_fraction':.75,
             'behavior_gate':.75, 'numerical_sham':.20, 'reconstruction_p95':.015, 'minimum_effect':.10, 'prediction_gain':.02,
             'positions':['last prompt token'], 'rescue_arms':RESCUE, 'family_interval':'paired bootstrap 95%'}
    plan = dict(schema='research_test_plan.v1', kind='real', title='长档案红蓝选源：残差直传、B32 接续与 B36 双臂恢复',
         objective='区分从 B26 写入的直接残差传递与 B26 至 B32 的再计算，预测 B36 八单元及下一词分差。',
         principle='最后 token 改读竞争记录，同位等幅对照。用清洁 B36/末层环境分别叠加 B26 与 B32 位移做两套不拟合预测。',
         hypothesis='冻结的 B26 直接传递或 B32 截面位移能分别优于相同长度位置剂量的文本基线与同一位移的旋转对照。',
         alternatives='中后层再计算、非目标单元、残差路径并行、归一化、B32 后跨层改写。',
         criteria='四个长度和早晚位置格均按历史 75% 行为门。B26 区域重建误差 P95≤1.5%，空操作选词相同且分差漂移≤0.20。四个留出组上，同一个候选的分差与八维激活 MSE 都须比历史题面加剂量和同幅旋转预测低至少 2%，家族配对 95% 区间下界 >0。源效应≥0.10 logit，家族区间下界 >0、至少 75% 家族实际剂量比 0.90–1.10。整体通过才启动 B36 的 skip 与八单元单独及联合恢复，比较各自同位等幅控制，记录交互和逐题首词。',
         domains=['KN'], family_ids=['context-color-binding','long-context-color-binding','source-selection','native-mlp-readout','residual-bypass'],
         dataset=dict(id='color-residual-bypass-14b', revision='1',case_count=len(rows),content_sha256=sig,questions_file_sha256=sig,
                      split_manifest_sha256=digest([(r['family_id'],r['split']) for r in rows]),
                      exposure='new disjoint families in both cohorts; new query frame in heldout_frame; Phase 3113 only for fit baseline'),
         acquisition=dict(model_id='Qwen3-14B',model_snapshot=prior.SNAPSHOT,precision='original BF16; recorded differences in FP32',
             tokenizer_sha256=file_sha(prior.MODEL/'tokenizer.json'),questions_file_sha256=sig,inputs_sha256=digest([r['token']['ids'] for r in rows]),
             code_sha256=digest(code),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),seed=SEED,
             generation=dict(batch=BATCH,padding=PAD,steps=6,script_args=['collect']),
             capture=dict(layers=[SOURCE,MID,RECEIVER],readouts=['last prompt token'],
                          boundary='B26 post-attention; B32 input; B36 post-attention and selected G/U/A; pretrained next-token readout')),
         analysis=dict(method_version=METHOD,selection=rules,code_sha256=digest(code),scoring_sha256=digest(rules),
                       required_artifact_roles=['questions','case_results','results','native_field']),
         entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'])
    validate_plan(plan)
    save(OUT/'plan.json',plan)
    print(json.dumps(dict(cases=len(rows), plan_sha256=digest(plan)),ensure_ascii=False),flush=True)


def load_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def baseline_models():
    questions = {row['case_id']:row for row in load_lines(REFERENCE/'questions.jsonl')}
    cases = {row['case_id']:row for row in load_lines(REFERENCE/'case_results.jsonl')}
    models = {}
    for contrast in source.CONTRASTS:
        features, targets = [], []
        for split in source.SPLITS:
            panel = f'{split}-{contrast}'
            with np.load(REFERENCE/f'{panel}-field.npz',allow_pickle=False) as raw:
                ids = raw['case_ids'].tolist()
                rows = [questions[id] for id in ids]
                margins = [cases[id][panel]['margin'] for id in ids]
                features.append(np.column_stack((text_features(rows),np.linalg.norm(raw['source_write_delta'],axis=1))))
                targets.append(np.column_stack(([row['clean']-row['route'] for row in margins],
                               raw['B36_route'][:,2]-raw['B36_clean'][:,2])))
        x, y = np.vstack(features), np.vstack(targets)
        models[contrast] = [fit(x,col) for col in y.T]
    return models


def cpu(tensor):
    return tensor.float().cpu().numpy().copy()


def attention(model, layer, panel, x, site, arm):
    q,k,v = model.qkv(layer,x,[angle.cuda() for angle in panel['angles']])
    heads = model.attention(layer,q,k,v,panel['mask'].cuda())
    trace = panel['trace']
    if arm=='source_clean':
        delta,_,mass,error = source.source_edits(model,panel,site,q,k,v,heads[site][:,HEAD])
        trace.update(source_mass=cpu(mass), source_error=cpu(error))
        changed = heads[site].clone()
        changed[:,HEAD] = (changed[:,HEAD].float()+delta).to(changed.dtype)
        route_heads = heads.index_put(site,changed)
        route_post = x+layer.self_attn.o_proj(route_heads.reshape(*x.shape[:-1],model.width).contiguous())
        trace['route_post'] = route_post[site]
    return x+layer.self_attn.o_proj(heads.reshape(*x.shape[:-1],model.width).contiguous())


def mlp(layer, post):
    norm = layer.post_attention_layernorm(post)
    g,u = layer.mlp.gate_proj(norm),layer.mlp.up_proj(norm)
    return g,u,layer.mlp.act_fn(g)*u


def variant_steps(model, layer, panel, j, units, rescue):
    t = model.t
    x = panel['x'].cuda()
    site = (t.arange(len(x),device=x.device),panel['c'].cuda())
    block = panel['trace']
    queries = panel['queries']
    if j==MID:
        block['mid_delta'] = cpu(queries['route'].cuda().float()-x[site].float())
    post = attention(model,layer,panel,x,site,'source_clean' if j==SOURCE else 'clean')
    clean = mlp(layer,post)
    panel['x'] = (post+layer.mlp.down_proj(clean[2])).cpu()
    if j<SOURCE:
        return
    if j==SOURCE:
        changed = block.pop('route_post')
        delta = changed.float()-post[site].float()
        control = source.rotated(post[site],delta)
        block.update(source_write_delta=cpu(delta), control_dose=cpu((control.float()-post[site].float()).norm(dim=1)))
        for arm, value in (('route',changed), ('matched',control)):
            full = post.index_put(site,value)
            queries[arm] = (full+layer.mlp.down_proj(mlp(layer,full)[2]))[site].cpu()
        return
    for arm in list(queries):
        edited = attention(model,layer,panel,x.index_put(site,queries[arm].cuda()),site,arm)
        fields = mlp(layer,edited)
        write = layer.mlp.down_proj(fields[2])
        output = edited+write
        queries[arm] = output[site].cpu()
        if j!=RECEIVER:
            continue
        block['B36_'+arm] = cpu(t.stack([v[site][:,units] for v in fields],dim=1))
        if arm!='route':
            continue
        block['receiver_delta'] = cpu(edited[site].float()-post[site].float())
        block['receiver_clean_post'] = cpu(post[site])
        if rescue:
            restored_a = fields[2][site].clone()
            restored_a[:,units] = clean[2][site][:,units]
            restored_write = layer.mlp.down_proj(fields[2].index_put(site,restored_a))[site]
            base = output[site]
            for name, recovered in (('skip',post[site]+write[site]),
                ('mlp',edited[site]+restored_write),('joint',post[site]+restored_write)):
                delta = recovered.float()-base.float()
                comparator = source.rotated(base,delta)
                queries[name+'_restore'],queries[name+'_control'] = recovered.cpu(),comparator.cpu()
                block[name+'_dose'] = cpu(t.stack((delta.norm(dim=1),(comparator.float()-base.float()).norm(dim=1)),dim=-1))
    if j==RECEIVER:
        block['B36_clean'] = cpu(t.stack([value[site][:,units] for value in clean],dim=1))
        for name in ('source','mid'):
            delta = t.as_tensor(block['source_write_delta' if name=='source' else 'mid_delta'],device=x.device)
            for key, value in ((name,(post[site].float()+delta).to(post.dtype)),(name+'_rotated',source.rotated(post[site],delta))):
                fields = mlp(layer,post.index_put(site,value))
                block['B36_'+key] = cpu(t.stack([v[site][:,units] for v in fields],dim=1))


def traces(model, rows, units, started, rescue=False):
    parts = []
    for chunk, group in enumerate(batched(rows,CHUNK)):
        begin = time.monotonic()
        panels = [source.packet(model,b,PAD)|dict(trace={},queries={}) for b in batched(group,BATCH)]
        for j in range(len(model.layers)):
            if j%5==0:
                prior.progress(f'{"recovery" if rescue else "carry"} chunk {chunk+1}',j,len(model.layers),begin,model)
            with model.block(j) as layer:
                for panel in panels:
                    variant_steps(model,layer,panel,j,units,rescue)
        for panel in panels:
            clean = prior.select_site(panel['x'],panel['c']).cuda()
            logits = {arm:model.logits(query.cuda()).float().cpu().numpy()
                      for arm,query in {'clean':clean,**panel['queries']}.items()}
            trace = panel['trace']
            for name in ('source','mid'):
                delta = model.t.as_tensor(trace['source_write_delta' if name=='source' else 'mid_delta'],device=clean.device)
                logits[name] = cpu(model.logits((clean.float()+delta).to(clean.dtype)))
                logits[name+'_rotated'] = cpu(model.logits(source.rotated(clean,delta)))
            parts.append(dict(rows=panel['rows'], **trace,
                 margin={arm:source.get_margins(z,panel['rows']) for arm,z in logits.items()},
                 top1={arm:z.argmax(1) for arm,z in logits.items()}))
        del panels
    return source.combine(parts)


def effect(values, doses, comparator):
    dose = doses[:,0]
    ratio = doses[:,1]/np.maximum(dose,1e-9)
    eligible = ((dose>=.01)&(.90<=ratio)&(ratio<=1.10)).reshape(-1,2).all(1)
    paired = (values-comparator).reshape(-1,2).mean(1)[eligible]
    ci = prior.ci(paired)
    avg = float(paired.mean()) if paired.size else None
    return dict(families=len(eligible),matched_families=int(eligible.sum()),effect=avg,ci95=ci,
                passed=bool(eligible.mean()>=.75 and avg is not None and avg>=.10 and ci[0]>0))


def predictions(trace, baseline):
    margins = trace['margin']
    clean = trace['B36_clean'][:,2]
    actual = np.column_stack((margins['clean']-margins['route'],trace['B36_route'][:,2]-clean))
    features = np.column_stack((text_features(trace['rows']),np.linalg.norm(trace['source_write_delta'],axis=1)))
    predicted = {'text_dose':np.column_stack([predict(features,model) for model in baseline])}
    for name in ('source','source_rotated','mid','mid_rotated'):
        predicted[name] = np.column_stack((margins['clean']-margins[name],trace['B36_'+name][:,2]-clean))
    result = {}
    for name in ('source','mid'):
        result[name] = {}
        for endpoint, cols in (('output',slice(0,1)),('B36',slice(1,None))):
            modes = ('text_dose',name,name+'_rotated')
            errors = [((predicted[mode][:,cols]-actual[:,cols])**2).reshape(-1,2,actual[:,cols].shape[1]).mean(axis=(1,2))
                      for mode in modes]
            means = [float(e.mean()) for e in errors]
            gains = [1-means[1]/max(means[i],1e-12) for i in (0,2)]
            intervals = [prior.ci(errors[i]-errors[1]) for i in (0,2)]
            result[name][endpoint] = dict(mse=means,gain=gains,ci95=intervals,
                passed=min(gains)>=.02 and min(v[0] for v in intervals)>0)
    return result, predicted


def write_panel(work, trace, key, records, artifacts, pred=None):
    filename = f'{key}-field.npz'
    check_write(work,24*2**20,operation='残差路径原生切片')
    arrays = {name:value for name,value in trace.items() if name not in ('rows','margin','top1')}
    arrays['case_ids'] = np.array([row['case_id'] for row in trace['rows']])
    if pred:
        arrays.update({'forecast_'+name:value for name,value in pred.items()})
    np.savez_compressed(work/filename,**arrays)
    artifacts.append({'path':filename,'role':'native_field','retention':'important'})
    for i,row in enumerate(trace['rows']):
        records[row['case_id']][key] = dict(file=filename,row=i,
            margin={arm:float(scores[i]) for arm,scores in trace['margin'].items()},
            top1={arm:int(ids[i]) for arm,ids in trace['top1'].items()})
    save(work/'artifacts.json',dict(schema='research_test_files.v1',files=artifacts))
    prior.jsonl(work/'case_results.jsonl',records.values())


def collect():
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease

    path, work = Path(os.environ['AI2050_TEST_QUESTIONS']),Path(os.environ['AI2050_TEST_WORK_DIR'])
    plan, preflight, review = [read(path.parent/name) for name in ('protocol.json','preflight.json','review.json')]
    rules = plan['analysis']['selection']
    receipt, original = parent_artifacts()
    if (not review.get('server_run_id') or not preflight.get('preflight_id') or preflight['plan_sha256']!=digest(plan)
            or file_sha(path)!=plan['dataset']['questions_file_sha256'] or rules['source_files']!=versions()
            or rules['parent_files']!=original or rules['parent_receipt']!=receipt['receipt_sha256']):
        raise ValueError('center preflight, source identity or reference verification failed')
    prior.checked_model_snapshot()
    rows = load_lines(path)
    baseline = baseline_models()
    run = review['server_run_id']
    report = dict(run_id=run,state='collecting',behavior={},numeric={},prediction={},effects={},rescue={},parent=receipt['run_id'])
    records,artifacts,groups = {},[],{}
    script_pack = work/'research-scripts.zip'
    with ZipFile(script_pack,'x',compression=ZIP_DEFLATED) as pack:
        for filename in versions():
            pack.write(ROOT/filename,filename)
    artifacts.append({'path':script_pack.name,'role':'script','retention':'core'})
    save(work/'artifacts.json',dict(schema='research_test_files.v1',files=artifacts))
    with GpuLease():
        engine = Engine()
        engine.model.requires_grad_(False)
        try:
            with engine.t.no_grad():
                for split in COHORTS:
                    for contrast in source.CONTRASTS:
                        key = f'{split}-{contrast}'
                        group = [r for r in rows if r['split']==split and r['contrast']==contrast]
                        groups[key] = group
                        start = time.monotonic()
                        natural = source.panels_for(engine,group,start,False)
                        scored = [r for panel in natural for r in prior.score(panel['rows'],panel['logits'],engine.tok,run)]
                        del natural
                        source.generation(engine,group,scored,start)
                        records.update((r['case_id'],r) for r in scored)
                        prior.jsonl(work/'case_results.jsonl',records.values())
                        report['behavior'][key] = prior.gate(scored)|dict(n=len(scored),free_correct=sum(r['free_correct'] for r in scored))
                        print(json.dumps(dict(panel=key,behavior=report['behavior'][key]),ensure_ascii=False),flush=True)
                        if not report['behavior'][key]['passed']:
                            continue
                        trace = traces(engine,group,rules['candidate'],start)
                        drift = float(np.max(np.abs(trace['margin']['clean']-[r['signed_margin'] for r in scored])))
                        recovered = int(np.sum(trace['top1']['clean']==[r['actual_token_id'] for r in scored]))
                        p95 = float(np.quantile(trace['source_error'],.95))
                        numeric = dict(drift=drift,top1=recovered,n=len(group),p95=p95,passed=drift<=.20 and recovered==len(group) and p95<=.015)
                        report['numeric'][key] = numeric
                        pred = None
                        if numeric['passed']:
                            doses = np.column_stack((np.linalg.norm(trace['source_write_delta'],axis=1),trace['control_dose']))
                            stats = effect(trace['margin']['matched'],doses,trace['margin']['route'])
                            stats['first_token_changes'] = int((trace['top1']['clean']!=trace['top1']['route']).sum())
                            report['effects'][key] = stats
                            report['prediction'][key],pred = predictions(trace,baseline[contrast])
                        write_panel(work,trace,key,records,artifacts,pred)
                        print(json.dumps(dict(panel=key,numeric=numeric,effect=report['effects'].get(key),
                              prediction=report['prediction'].get(key)),ensure_ascii=False),flush=True)
                supported = [name for name in ('source','mid') if all(
                    report['effects'].get(key,{}).get('passed') and
                    all(s['passed'] for s in report['prediction'][key][name].values()) for key in groups)]
                report['supported_predictors'] = supported
                if supported:
                    for key,group in groups.items():
                        trace = traces(engine,group,rules['candidate'],time.monotonic(),True)
                        margins = trace['margin']
                        result = {name:effect(margins[name+'_restore'],trace[name+'_dose'],margins[name+'_control'])
                                  for name in ('skip','mlp','joint')}
                        result['interaction'] = float((margins['joint_restore']-margins['skip_restore']-
                                margins['mlp_restore']+margins['route']).mean())
                        report['rescue'][key] = result
                        write_panel(work,trace,'rescue-'+key,records,artifacts)
                        print(json.dumps(dict(panel=key,rescue=result),ensure_ascii=False),flush=True)
                report['state'] = 'receiver_factorial_measured' if supported else 'residual_prediction_gate_not_passed'
        finally:
            engine.close()
    save(work/'conclusion.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:
        prepare()
    elif sys.argv[1:]==['collect']:
        collect()
    else:
        raise SystemExit('usage: color_residual_bypass.py prepare|collect')
