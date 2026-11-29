"""Prospective B39 red/blue unit, gate, value and write interventions on one read position."""
from collections import defaultdict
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
ENTRY = ROOT/'tests/glm5/color_b39_boundary.py'
sys.path[:0] = [str(ROOT), str(ENTRY.parent)]
import color_late_mlp as late
from color_late_mlp import previous, prior, source, read, save, digest, file_sha
from deploy.storage_policy import checked_dir, check_write
from deploy.test_archive_client import runtime_identity
from shared.dist_protocol.test_archive import validate_plan

OUT = ROOT/'tests/glm5/result/color_b39_boundary_14b_v1'
METHOD = 'color-b39-boundary.v1'
FRAMES = ('seal','ledger')
SEED = 311839
N_FAMILY = 32
GRID = (.25,.375,.5,.625,.75)
BOUND = 2.
MIN_FAMILY = 12
BLOCK = 39
cpu = previous.cpu


def sources():
    return late.versions() | {ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}


def materials(tok):
    old = [r for r in late.discovery() if r['study_split']=='diagnostic']
    choices = old[0]['choices']
    rows = [r|dict(panel='diagnostic') for r in old]
    for frame_no,frame in enumerate(FRAMES):
        for i in range(N_FAMILY):
            code = 813000+frame_no*1000+i
            notes = random.Random(SEED+code).sample(prior.NOTES,len(prior.NOTES))
            early,length = bool(i%2),('standard','extended')[i//2%2]
            target = i//4%2
            labels = [f'{prefix}{code}' for prefix in ('M','V')]
            cue,other = labels[target],labels[1-target]
            family = f'b39-{frame}-{i:03d}'
            pair = []
            for arm in range(2):
                hues = prior.COLORS[::-1] if arm^(i//8%2) else prior.COLORS
                if frame=='seal':
                    intro = '封签复核记录。两张票的流水号相同，请以字母区分。'
                    entries = [f'封签 {tag} 的验收栏写着「{hue}」。' for tag,hue in zip(labels,hues)]
                    ask = f'待填的是 {cue}；{other} 也在同一批。请只填待填封签登记的颜色。'
                else:
                    intro = '库房账页转录。下列货号共享数字部分，各自有独立的登记。'
                    entries = [f'账页索引 {tag}，外观一栏为「{hue}」。' for tag,hue in zip(labels,hues)]
                    ask = f'排除 {other} 后，余下那条 {cue} 的外观栏应抄哪个颜色？只填写颜色。'
                before = 2 if early else 8
                for n in range(before+3,len(notes)):
                    lines = [intro,*notes[:before],entries[0],notes[before],entries[1],*notes[before+1:n],ask]
                    user = '\n'.join(lines)
                    prompt = tok.apply_chat_template([dict(role='user',content=user)],tokenize=False,
                                                     add_generation_prompt=True,enable_thinking=False)
                    enc = tok(prompt,add_special_tokens=False,return_offsets_mapping=True)
                    if len(enc.input_ids)>=(480 if length=='standard' else 680):
                        break
                if len(enc.input_ids)>late.PAD-6:
                    raise ValueError('input exceeds frozen width')
                regions = prior.spans(enc.offset_mapping,prompt,{f'record{j}':t for j,t in enumerate(entries)})
                slots = []
                for line,hue in zip(entries,hues):
                    pos = prompt.index(line)+line.index(hue)
                    slots.append(next(j for j,(a,b) in enumerate(enc.offset_mapping) if a<=pos<b))
                pair.append(dict(case_id=f'{family}-{arm}',family_id=family,panel=frame,split=frame,
                                 arm=arm,expected=hues[target],target=target,early=early,length=length,
                                 choices=choices,assigned=list(hues),labels=labels,input=user,prompt=prompt,
                                 token=dict(ids=enc.input_ids,slots=slots,regions=regions,read=len(enc.input_ids)-1)))
            prior.validate_pair(pair)
            rows.extend(pair)
    seen = {digest(r['token']['ids']) for path in (late.PARENT/'questions.jsonl',late.OUT/'questions.jsonl')
            for r in previous.load_lines(path)}
    fresh = [digest(r['token']['ids']) for r in rows if r['panel']!='diagnostic']
    if len(set(fresh))!=len(fresh) or set(fresh)&seen:
        raise ValueError('material overlap')
    return rows


def prepare():
    from transformers import AutoTokenizer
    checked_dir(OUT,2*2**30,operation='B39 临界选词')
    proof,_ = late.parent()
    rows = materials(AutoTokenizer.from_pretrained(prior.MODEL,local_files_only=True))
    questions = OUT/'questions.jsonl'
    prior.jsonl(questions,rows)
    sha,code = file_sha(questions),sources()
    first=OUT/'run-storage/scratch/routine/run-sx2czmwv'
    calibration=read(first/'server-receipt.json')
    if (not calibration['readback_verified'] or file_sha(first/'questions.jsonl')!=sha
        or read(first/'conclusion.json')['state']!='diagnostic_replay_failed'):
        raise ValueError('revised local kernel must preserve the original unopened holdout')
    rules = dict(layers=[39],source_files=code,source_run=proof['run_id'],receipt=proof['receipt_sha256'],
                 repair_of=calibration['run_id'],repair_receipt=calibration['receipt_sha256'],
                 kernel='retain full native MLP row and LM-head batch dimensions for every intervention; unchanged gates and inputs',
                 flip=late.FLIP,rank='descending (Aclean-Aroute)*Wdown.T*gradient(margin at route); stable ties',
                 families=N_FAMILY,frames=FRAMES,critical=BOUND,min_families=MIN_FAMILY,
                 grid=GRID,groups=[1,4,16,64],random_group=16,random_seed=SEED,
                 behavior=.75,source_tol=.015,margin_tol=.2,effect=.1,minimum_match=.75,dose=[.9,1.1],
                 local_mechanism='native originals, native B26/H36 rerouting, and paired post-attention interpolation reported separately',
                 interval='paired family bootstrap 95%; top1 candidate and nested groups prespecified; singles 2-4 descriptive',
                 group_decision='both frames must pass independently for each substrate; require matched correct-token gain in both frames to claim changed word; no uniqueness claims',
                 group_gain='test top16 vs top1 paired effect, then top64 vs top16; major single requires >=80% of whole matched effect in both frames with whole passing',
                 gate_value='G and U separate native replacements at top16; zero top16 at host and restore original A; remove down columns and add back; report all even if group fails')
    plan=dict(schema='research_test_plan.v1',kind='real',title='B39 红蓝临界选词的单元、门控、值与输出写入',
        objective='查蓝转红原题中 B39 的救援由单元或小组承担到什么程度，并用两套新长句验证。',
        principle='仅用已见蓝转红原题作梯度定位并冻结。对新家族先以完整自由生成和未编辑的首词分差筛临界样本，再做末位 B39 BF16 原生干预。',
        hypothesis='冻结的小组比最强单元恢复更多正确色分差，且能在临界样本恢复首词。',
        alternatives='其他单元、上游残差、词形或几何混合造成的临界点、原题特异性。',
        criteria='两句式分别达到四格75%原生行为门和75%自由生成。天然、B26改读、配对B39输入插值分别以红蓝首词且绝对分差≤2入组。插值按固定网格最近边界择点并要求两个原生端点分别答对。每句式至少12家族、含两种目标色。实际写入剂量≥0.01且比0.90至1.10的家族≥75%。恢复减等幅的家族平均分差≥0.10且95%家族区间下界>0。归因不计作因果。首词另验较等幅多恢复的比例及其区间。天然临界使用对面供体，按正确色下降计方向，和恢复分别统计。',
        domains=['KN'],family_ids=['long-context-color-binding','source-selection','late-mlp-write','b39-boundary'],
        dataset=dict(id='color-b39-boundary-14b',revision='2-native-gemm',case_count=len(rows),content_sha256=sha,
                     questions_file_sha256=sha,split_manifest_sha256=digest([(r['case_id'],r['panel']) for r in rows]),
                     exposure='one previously seen 2-view family for calibration; two new wordings with disjoint entities and pairs'),
        acquisition=dict(model_id='Qwen3-14B',model_snapshot=prior.SNAPSHOT,tokenizer_sha256=file_sha(prior.MODEL/'tokenizer.json'),
                         questions_file_sha256=sha,inputs_sha256=digest([r['token']['ids'] for r in rows]),precision='native BF16',
                         environment_sha256=digest(runtime_identity()),code_sha256=digest(code),entrypoint_sha256=file_sha(ENTRY),
                         seed=SEED,generation=dict(batch=4,padding=late.PAD,steps=6,script_args=['collect']),
                         capture=dict(layers=[39],readouts=['last prompt token'],boundary='post-attention, G/U/A, down write, final logits')),
        analysis=dict(method_version=METHOD,selection=rules,scoring_sha256=digest(rules),code_sha256=digest(code),
                      required_artifact_roles=['questions','case_results','results','native_field']),
        entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'])
    validate_plan(plan)
    save(OUT/'plan.json',plan)
    print('frozen',len(rows),digest(plan),flush=True)


def capture(model,rows,mid=None):
    """Keep the native full-sequence GEMM shape for both references."""
    t=model.t
    started=time.monotonic()
    packets=[source.packet(model,p,late.PAD)|dict(trace={},route=None) for p in batched(rows,4)]
    for b in range(40):
        if b%5==0:
            prior.progress('B39 source/capture',b,40,started,model)
        with model.block(b) as layer:
            for p in packets:
                x=p['x'].cuda()
                site=(t.arange(len(x),device=x.device),p['c'].cuda())
                post,_=late.attention(model,layer,p,x,site,b==source.SOURCE and mid is None)
                end=post+layer.mlp(layer.post_attention_layernorm(post))
                if b==32 and mid is not None:
                    change=t.as_tensor(np.stack([mid[r['case_id']] for r in p['rows']]),device=x.device)
                    p['route']=(x[site].float()+change).to(x.dtype).cpu()
                if b==source.SOURCE and mid is None:
                    rpost=post.index_put(site,p['trace'].pop('route_post'))
                elif p['route'] is not None:
                    rx=x.index_put(site,p['route'].cuda())
                    rpost,_=late.attention(model,layer,p,rx,site)
                else:
                    rpost=None
                if rpost is not None:
                    rend=rpost+layer.mlp(layer.post_attention_layernorm(rpost))
                    p['route']=rend[site].cpu()
                p['x']=end.cpu() if b<39 else None
                if b==39:
                    p.update(clean_post=post[site].cpu(),route_post=rpost[site].cpu(),clean=end[site].cpu())
    return packets


def scores(model,row,y):
    batch=2 if row['panel']=='diagnostic' else 4
    parts=[]
    for part in y.split(batch):
        filled=model.t.cat([part,part[:1].expand(batch-len(part),-1)])
        parts.append(model.logits(filled)[:len(part)])
    logits=model.t.cat(parts).float()
    pos=row['choices'][row['expected']]
    neg=row['choices'][next(c for c in row['choices'] if c!=row['expected'])]
    m=logits[:,pos].logsumexp(-1)-logits[:,neg].logsumexp(-1)
    return cpu(m),logits.argmax(-1).cpu().tolist()


def freeze_units(model,layer,row,clean_post,route_post,route):
    a=endpoint(layer,clean_post)[2]
    b=endpoint(layer,route_post)[2]
    grad,_,_=late.output_grads(model,[row],route,route)
    value=cpu((a-b).float()*(grad@layer.mlp.down_proj.weight.float()))[0]
    order=np.argsort(-value,kind='stable')[:64].tolist()
    background=np.setdiff1d(np.arange(len(value)),order)
    random_ids=np.random.default_rng(SEED).choice(background,16,replace=False).tolist()
    return dict(mlp=39,units=order,random=random_ids,attribution=value[order].tolist(),source=row['case_id']),value


def full_rows(layer,values):
    import torch
    return torch.cat([values,values[:1].expand(layer.boundary_rows-len(values),-1)])


def down(layer,values):
    return layer.mlp.down_proj(full_rows(layer,values))[:len(values)]


def endpoint(layer,post):
    g,u,a=previous.mlp(layer,full_rows(layer,post))
    g,u,a=(v[:len(post)].clone() for v in (g,u,a))
    w=down(layer,a)
    return g,u,a,w,post+w


def write_arms(model,layer,row,base,donor,candidate):
    """Use the same read position for every arm. Retain actual changes after BF16 residual addition."""
    t=model.t
    g,u,a,w,y=endpoint(layer,base)
    gd,ud,ad,wd,_=endpoint(layer,donor)
    units=candidate['units']
    ids=units[:16]
    names=[]
    values=[]
    origins=[]
    edits=[]
    def add(name,value,origin):
        names.append(name)
        values.append(value)
        origins.append(origin)
    def edit(indices,changed):
        edited=a.clone()
        edited[:,indices]=changed
        edits.append(edited)
        return len(edits)-1
    add('whole',base+wd,y)
    for k in (1,4,16,64):
        group=units[:k]
        add(f'top{k}',edit(group,ad[:,group]),y)
    for j in (1,2,3):
        group=units[j:j+1]
        add(f'single{j+1}',edit(group,ad[:,group]),y)
    group=candidate['random']
    add('random16',edit(group,ad[:,group]),y)
    add('gate16',edit(ids,layer.mlp.act_fn(gd[:,ids])*u[:,ids]),y)
    add('up16',edit(ids,layer.mlp.act_fn(g[:,ids])*ud[:,ids]),y)
    for group,name in ((units[:1],'block1'),(ids,'block16')):
        zero=edit(group,t.zeros_like(a[:,group]))
        add(name,zero,y)
        add('restore'+name.removeprefix('block'),y,zero)
    # Isolate the selected columns after down projection, retaining the original upstream G/U/A.
    cols=layer.mlp.down_proj.weight[:,ids].float()
    contrib=(a[:,ids].float()@cols.T)
    without=(w.float()-contrib).to(w.dtype)
    deleted=base+without
    add('write_block16',deleted,y)
    add('write_restore16',base+w,deleted)
    recovered_write=(w.float()+(ad[:,ids].float()-a[:,ids].float())@cols.T).to(w.dtype)
    add('write_swap16',base+recovered_write,y)
    edited_y=base+down(layer,t.cat(edits))
    def resolve(entries):
        return t.cat([edited_y[v:v+1] if isinstance(v,int) else v for v in entries])
    targets=resolve(values)
    origin=resolve(origins)
    shift=targets.float()-origin.float()
    ctrl=source.rotated(origin,shift)
    marg,tops=scores(model,row,t.cat([y,targets,ctrl]))
    doses=cpu(t.stack([shift.norm(dim=-1),(ctrl.float()-origin.float()).norm(dim=-1)],dim=1))
    n=len(names)
    measured={name:dict(m=float(marg[i+1]),control=float(marg[n+i+1]),token=tops[i+1],
                  control_token=tops[n+i+1],dose=doses[i].tolist()) for i,name in enumerate(names)}
    fields=cpu(t.stack([v[0,units] for v in (g,u,a,gd,ud,ad)]))
    return dict(base=float(marg[0]),token=tops[0],arms=measured),fields


def effects(records,frame,mode):
    rows=[r for r in records if r['panel']==frame and mode in r['conditions']]
    families={r['family_id'] for r in rows}
    out=dict(cases=len(rows),families=len(families),both_colors=len({r['expected'][0] for r in rows})==2,arms={})
    grouped={}
    for name in (rows[0]['conditions'][mode]['arms'] if rows else []):
        values=defaultdict(list)
        for r in rows:
            v=r['conditions'][mode]['arms'][name]
            d,c=v['dose']
            if d<.01 or not .9<=c/d<=1.1:
                continue
            sign=-1 if mode=='natural' and name not in ('block1','block16','restore1','restore16','write_block16','write_restore16') else 1
            if name in ('block1','block16','write_block16'):
                sign=-1
            valid=r['answer_ids']
            values[r['family_id']].append((sign*(v['m']-v['control']),sign*(int(v['token'] in valid)-int(v['control_token'] in valid))))
        means={k:np.mean(v,axis=0) for k,v in values.items()}
        grouped[name]=means
        if not means:
            out['arms'][name]=dict(n=0,passed=False,word_pass=False)
            continue
        val,word=np.array(list(means.values())).T
        ok=len(means)>=max(MIN_FAMILY,.75*len(families)) and out['both_colors']
        ci=prior.ci(val)
        wc=prior.ci(word)
        out['arms'][name]=dict(n=len(means),value=float(val.mean()),ci=ci,word=float(word.mean()),word_ci=wc,
                              passed=bool(ok and val.mean()>=.1 and ci[0]>0),word_pass=bool(ok and wc[0]>0))
    out['increments']={}
    for after,before in (('top16','top1'),('top64','top16'),('top16','random16')):
        a,b=grouped.get(after,{}),grouped.get(before,{})
        common=sorted(set(a)&set(b))
        diff=[a[k][0]-b[k][0] for k in common]
        if diff:
            ci=prior.ci(diff)
            out['increments'][after+'-'+before]=dict(n=len(diff),value=float(np.mean(diff)),ci=ci,
                passed=bool(len(diff)>=max(MIN_FAMILY,.75*len(families)) and out['both_colors'] and np.mean(diff)>=.1 and ci[0]>0))
    return out


def collect(*,frames=FRAMES,version_fn=sources,reuse=None,intervene=write_arms,finish=None):
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    questions=Path(os.environ['AI2050_TEST_QUESTIONS'])
    work=Path(os.environ['AI2050_TEST_WORK_DIR'])
    plan,check,review=[read(questions.parent/p) for p in ('protocol.json','preflight.json','review.json')]
    proof,_=late.parent()
    selection=plan['analysis']['selection']
    if (not review.get('server_run_id') or not check.get('preflight_id') or check['plan_sha256']!=digest(plan)
        or file_sha(questions)!=plan['dataset']['questions_file_sha256'] or selection['source_files']!=version_fn()
        or selection['receipt']!=proof['receipt_sha256']):
        raise ValueError('run, preflight, parent or materials changed')
    prior.checked_model_snapshot()
    rows=previous.load_lines(questions)
    run=review['server_run_id']
    report=dict(run_id=run,reference=proof['run_id'],state='started',behavior={},numeric={},effects={})
    artifacts=[dict(path='research-scripts.zip',role='script',retention='core')]
    with ZipFile(work/'research-scripts.zip','x',compression=ZIP_DEFLATED) as pack:
        for name in version_fn():
            pack.write(ROOT/name,name)
    records={}
    def flush():
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=artifacts))
        save(work/'conclusion.json',report)
        prior.jsonl(work/'case_results.jsonl',records.values())
    flush()
    old_scores={r['case_id']:r for r in previous.load_lines(late.PARENT/'case_results.jsonl')}
    mid=late.saved_mid()
    if reuse:
        candidate=reuse(work,run,report,records,artifacts,plan,rows)
        flush()
    with GpuLease():
        model=Engine()
        model.model.requires_grad_(False)
        try:
            with model.t.no_grad():
                for frame in (frames if reuse else ('diagnostic',*frames)):
                    active=[r for r in rows if r['panel']==frame]
                    packets=capture(model,active,mid if frame=='diagnostic' else None)
                    scored=[r for p in packets for r in prior.score(p['rows'],cpu(model.logits(p['clean'].cuda())),model.tok,run)]
                    if frame!='diagnostic':
                        source.generation(model,active,scored,time.monotonic())
                        gate=prior.gate(scored)
                        free={key:np.mean([r['free_correct'] for r in scored if (r['length'],r['early'])==key])
                              for key in {(r['length'],r['early']) for r in scored}}
                        report['behavior'][frame]=dict(passed=bool(gate['passed'] and min(free.values())>=.75),
                            original=gate,free_correct=sum(r['free_correct'] for r in scored),total=len(scored),
                            free_cells={str(k):float(v) for k,v in free.items()})
                    for r,q in zip(scored,active,strict=True):
                        records[r['case_id']]=r|dict(panel=frame,answer_ids=q['choices'][q['expected']],conditions={},screen={})
                    with model.block(39) as layer:
                        layer.boundary_rows=(2 if frame=='diagnostic' else 4)*late.PAD
                        clean=model.t.cat([p['clean_post'] for p in packets]).cuda()
                        routed=model.t.cat([p['route_post'] for p in packets]).cuda()
                        clean_end=model.t.cat([p['clean'] for p in packets]).cuda()
                        route_end=model.t.cat([p['route'] for p in packets]).cuda()
                        if frame=='diagnostic':
                            i=next(i for i,q in enumerate(active) if q['case_id']==late.FLIP)
                            candidate,gradient=freeze_units(model,layer,active[i],clean[i:i+1],routed[i:i+1],route_end[i:i+1])
                            save(work/'candidate.json',candidate)
                            np.savez_compressed(work/'diagnostic-attribution.npz',scores=gradient)
                            artifacts.extend([dict(path='candidate.json',role='derived',retention='important'),
                                              dict(path='diagnostic-attribution.npz',role='native_field',retention='important')])
                            report.update(candidate=candidate,candidate_sha256=digest(candidate))
                            print('candidate frozen',digest(candidate),candidate['units'][:16],flush=True)
                        elif digest(read(work/'candidate.json'))!=report['candidate_sha256']:
                            raise ValueError('candidate changed before holdout')
                        selected=[]
                        drift=[]
                        top_ok=True
                        raw=[]
                        for i,q in enumerate(active):
                            rec=records[q['case_id']]
                            a,b=clean[i:i+1],routed[i:i+1]
                            pair=clean[[i^1]]
                            native=model.t.cat([clean_end[i:i+1],route_end[i:i+1]])
                            cg,cu,ca,_,cy=endpoint(layer,a)
                            rg,ru,ra,_,ry=endpoint(layer,b)
                            ends=model.t.cat([cy,ry])
                            m,top=scores(model,q,model.t.cat([native,ends]))
                            drift.extend(abs(m[:2]-m[2:]))
                            top_ok=top_ok and top[:2]==top[2:]
                            if frame=='diagnostic':
                                ref=old_scores[q['case_id']]
                                # Phase 3115 stores arm outputs on its panel record.
                                values=ref[f"{q['split']}-{q['contrast']}"]
                                drift.extend([abs(m[0]-values['margin']['clean']),abs(m[1]-values['margin']['route'])])
                                top_ok=top_ok and top[:2]==[values['top1']['clean'],values['top1']['route']]
                            screen=dict(clean=float(m[0]),route=float(m[1]),clean_token=top[0],route_token=top[1])
                            rec['screen']=screen
                            valid=sum(q['choices'].values(),[])
                            candidates=[]
                            if frame=='diagnostic':
                                candidates.append(('diagnostic',b,a))
                            else:
                                if abs(m[0])<=BOUND and top[0] in valid:
                                    candidates.append(('natural',a,pair))
                                if abs(m[1])<=BOUND and top[1] in valid and rec['free_correct']:
                                    candidates.append(('routed',b,a))
                                if rec['free_correct'] and scored[i^1]['free_correct']:
                                    mixed=model.t.cat([((1-weight)*a.float()+weight*pair.float()).to(a.dtype) for weight in GRID])
                                    _,_,_,_,hybrid=endpoint(layer,mixed)
                                    vals,tokens=scores(model,q,hybrid)
                                    screen['grid']=[dict(weight=w,m=float(v),token=t) for w,v,t in zip(GRID,vals,tokens)]
                                    eligible=[j for j in range(len(GRID)) if abs(vals[j])<=BOUND and tokens[j] in valid]
                                    if eligible:
                                        j=min(eligible,key=lambda j:(abs(vals[j]),j))
                                        screen['weight']=GRID[j]
                                        candidates.append(('paired',mixed[j:j+1],a))
                            rec['eligible']=[name for name,_,_ in candidates]
                            selected.append(candidates)
                            raw.append(cpu(model.t.stack([v[0,candidate['units']] for v in (cg,cu,ca,rg,ru,ra)])))
                        source_error=[v for p in packets for v in p['trace'].get('source_error',[])]
                        p95=float(np.quantile(source_error,.95)) if source_error else None
                        num=dict(max_margin_error=float(max(drift)),same_top1=bool(top_ok),source_p95=p95)
                        num['passed']=bool(num['max_margin_error']<=.20 and top_ok and (p95 is None or p95<=.015))
                        report['numeric'][frame]=num
                        ok=num['passed'] and (frame=='diagnostic' or report['behavior'][frame]['passed'])
                        # Lock all eligibility before looking at any causal response.
                        save(work/f'{frame}-screen.json',dict(numerical=num,gate=ok,rows=[
                            dict(case_id=q['case_id'],eligible=records[q['case_id']]['eligible'],**records[q['case_id']]['screen'])
                            for q in active]))
                        artifacts.append(dict(path=f'{frame}-screen.json',role='derived',retention='important'))
                        fields={}
                        tick=time.monotonic()
                        for i,(q,cases) in enumerate(zip(active,selected)):
                            rec=records[q['case_id']]
                            if i%12==0:
                                prior.progress(frame+' B39 native edits',i,len(active),tick,model)
                            for mode,base,donor in cases if ok else ():
                                outcome,values=intervene(model,layer,q,base,donor,candidate)
                                rec['conditions'][mode]=outcome
                                fields[f'{i}_{mode}']=values
                            rec['native_row']=i
                        name=frame+'-b39.npz'
                        check_write(work,12*2**20,operation='保存实测 B39 原场')
                        np.savez_compressed(work/name,case_ids=[q['case_id'] for q in active],units=candidate['units'],
                            original=np.stack(raw),clean_post=clean.contiguous().view(model.t.uint16).cpu().numpy(),
                            route_post=routed.contiguous().view(model.t.uint16).cpu().numpy(),**fields)
                        artifacts.append(dict(path=name,role='native_field',retention='important'))
                        report['effects'][frame]={mode:effects(list(records.values()),frame,mode) for mode in
                            (('diagnostic',) if frame=='diagnostic' else ('natural','routed','paired'))}
                        flush()
                        print(json.dumps(dict(frame=frame,numerical=num,gate=ok,samples={k:v['cases'] for k,v in report['effects'][frame].items()})),flush=True)
                        if frame=='diagnostic' and not ok:
                            report['state']='diagnostic_replay_failed'
                            flush()
                            return
                report['state']='completed'
                if finish:
                    finish(report,records,plan)
                flush()
        finally:
            model.close()


if __name__=='__main__':
    if sys.argv[1:]==['prepare']:
        prepare()
    elif sys.argv[1:]==['collect']:
        collect()
    else:
        raise SystemExit('expected prepare or collect')
