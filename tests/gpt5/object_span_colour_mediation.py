"""Block only the noun value writes of eight frozen Qwen3-14B heads and rescue native B39 cells."""
import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest

from colour_source_fallible_card import HERE, previous, routine, runtime_identity
from green_source_shape_technical import (CENTER, TOKEN_FILE, MDL, Center, Client, GpuLease, assert_closed,
    bounded_engine, checked_dir, digest, file_sha, parent_receipt, read, save, snapshot, validate_plan)
import object_span_colour_transfer as transfer
from real_object_color_material import COLORS
from white_source_shape_field_preflight import lines


OUT=HERE/'result/object_span_colour_mediation_v1'
SCRIPT=HERE/'object_span_colour_mediation.py'
METHOD='qwen14-frozen-eight-noun-heads-native-mediation.v1'
APPROVAL='批准本次路径干预'
SEED=371102
LIMIT=720
TECH='Require exact clean original-value restoration at all eight intervention sites and identical final vocabulary. Require >=98% same unrestricted clean first token and max absolute difference <=0.51 for the 11 centered colour scores against the original public fields.'
DOSE='At each site apply pairwise right-angle rotation of the actual local FP32 difference of two BF16 outputs. Choose the closest realized control length on a fixed scale grid [0.7,1.3] in steps of .02. A valid site requires dose >=.01, ratio [.9,1.1] and absolute cosine <=.15. Never select with outcome.'
GATE='Within each of two photo reference colours and two wordings use the fixed clean strongest other colour. Source effect = control minus blocked target margin. Rescue = clean group replacement minus matched rotation at the blocked endpoint. Each effect requires >=16/20 and >=80% dose-valid distinct nouns, positive median >=0.10 and one-sided exact sign p times 8 <=.05. Full mediation claim requires both tests in all four cells plus calibration. Report all rows including errors.'
PRED='Independent external data source with historical exposure. For each frame predict centered 11-colour logits using frozen eight measured noun writes. Require >=10% smaller MAE and one-sided paired sign p times 6 <=.05 against each fixed mean, direct embedding and spelling method.'


def material():
    prior={r['noun'].strip().casefold() for r in lines(transfer.HEAD/'case_results.jsonl')}
    vg={r['case_id']:r for r in lines(transfer.OUT/'questions.jsonl') if r['source']=='VG'}
    scored=[r for r in lines(transfer.OUT/'case_results.jsonl') if r['panel'].startswith('VG-')]
    cohort={r['noun'] for r in scored if r['noun'].strip().casefold() not in prior}
    pools={c:[] for c in COLORS}
    for r in scored:
        if r['frame']==0 and r['noun'] in cohort:
            pools[r['reference']].append(r['noun'])
    for pool in pools.values():
        pool.sort(key=lambda n:digest([SEED,n]))
    names=pools['green'][:20]+pools['gray'][:20]
    if len(set(names))!=40:
        raise ValueError('Missing primary reference nouns')
    others=[pools[c][:] for c in COLORS if c not in ('green','gray')]
    while len(names)<88 and any(others):
        for pool in others:
            if pool and len(names)<88:
                names.append(pool.pop(0))
    lookup={(r['noun'],r['frame']):r for r in scored}
    qs=[]
    for name in names:
        for frame in (0,1):
            r=lookup[name,frame]
            q=vg[r['case_id']]
            if q['lexical'] or len(q['input_ids'])>64 or not q['span'] or q['expected']!=r['reference']:
                raise ValueError('Inconsistent original question')
            qs.append(q|dict(archived_first=r['actual_first_token'],archived_centered=r['actual_colours'],
                            baselines={k:r['predictions'][k] for k in ('mean','embedding','spelling')}))
    if len(set(names))!=88 or len({q['case_id'] for q in qs})!=176:
        raise ValueError('Incomplete panel')
    return qs


def launch():
    checked_dir(OUT,2*2**30,operation='物名通路与末层颜色组原模型干预')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    prop=read(OUT/'proposal.json')
    auth=read(OUT/'researcher-decision.json')
    if prop['status']!='proposed' or auth!=dict(decision=APPROVAL,proposal_sha256=file_sha(OUT/'proposal.json')):
        raise ValueError('Missing authorization')
    if cli.request('/runs?method='+METHOD+'&limit=2')['total']:
        raise ValueError('Existing acquisition; check its state before starting another')
    parents={}
    for key,folder,files in [('decoder',transfer.OUT,('questions.jsonl','case_results.jsonl','frozen-readout.json','conclusion.json')),
            ('units',transfer.HEAD,('case_results.jsonl','frozen-candidates.json','protocol.json'))]:
        parents[key]=parent_receipt(cli,folder,files)
        if parents[key]['status']!='current_center_verified':
            raise ValueError('Parent failed current receipt audit')
    old=read(transfer.HEAD/'protocol.json')
    source=old['acquisition']
    if snapshot(MDL)!=source['model_snapshot'] or file_sha(MDL/'tokenizer.json')!=source['tokenizer_sha256']:
        raise ValueError('Snapshot differs')
    qs=material()
    previous.write_jsonl(OUT/'questions.jsonl',qs)
    frozen=read(transfer.OUT/'frozen-readout.json')
    sets=read(transfer.HEAD/'frozen-candidates.json')
    design=dict(proposal=prop,permission=auth,parents=parents,choices=old['analysis']['selection']['choices'],
        heads=frozen['heads'],centers=frozen['center_per_head'],output_center=frozen['output_center'],
        groups={c:sets[c]['units'] for c in ('green','gray')},dose=DOSE,calibration=TECH,mediation=GATE,
        prediction=PRED,seed=SEED,selection='Hash ordered within each reference colour then round robin among remaining colours. Use all cases without conditioning on the model answer.',
        geometry=[12,64],dependencies={p.name:file_sha(p) for p in (transfer.SCRIPT,HERE/'real_object_color_native.py',
            HERE/'colour_source_fallible_card.py',HERE/'c022_bounded_bf16_reader.py',HERE.parent/'glm5/kv_bf_q14.py')})
    qsha=file_sha(OUT/'questions.jsonl')
    code=file_sha(SCRIPT)
    plan=old|dict(title='无色提示物名到输出色词的八头阻断与末层颜色单元恢复',
        objective=prop['primary'],principle=prop['mediation'],criteria=GATE+' '+PRED,
        alternatives='Other heads, earlier distributed context, formatting, nonlinear competition, label ambiguity or an output effect without native mediation.',
        hypothesis='Eight shared noun-span writes predict and help produce target-colour margins, partly through native B39 activities.',
        dataset=dict(id='vg-object-eight-head-external',revision='v1',questions_file_sha256=qsha,content_sha256=qsha,
            case_count=len(qs),split_manifest_sha256=digest([q['case_id'] for q in qs]),exposure=prop['questions']),
        acquisition=source|dict(questions_file_sha256=qsha,code_sha256=code,entrypoint_sha256=code,
            environment_sha256=digest(runtime_identity()),inputs_sha256=digest([q['input_ids'] for q in qs]),seed=SEED,
            generation=dict(script_args=['worker'],batch=12,width=64,greedy_steps=1),
            capture=dict(layers=sorted({h['block'] for h in design['heads']}|{39}),readouts=['final query','object span'],
                         boundary='Native BF16 vocabulary per arm, FP32 noun-span colour writes, native B39 group activities, realized residual doses.')),
        analysis=dict(method_version=METHOD,selection=design,code_sha256=code,scoring_sha256=digest(design),
            required_artifact_roles=['native_field','questions','case_results','results','protocol','script','log','reproducibility']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',cli.preflight(plan))
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=2.,
        archive_decision='new_acquisition',archive_reason='Previously unmeasured noun-span path manipulations and endpoint rescues on external objects.',
        archive_source_run_id='',center=CENTER,token_file=TOKEN_FILE,model_snapshot=source['model_snapshot'],
        tokenizer_sha256=source['tokenizer_sha256'],seed=SEED,script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def rotate_control(t,base,delta):
    direction=t.stack((-delta[:,1::2],delta[:,::2]),dim=-1).reshape_as(delta)
    target=delta.norm(dim=-1)
    grid=t.linspace(.70,1.30,31,device=delta.device)
    realized=(base.float()[None]+grid[:,None,None]*direction[None]).to(base.dtype).float()-base.float()
    norms=realized.norm(dim=2)
    idx=(norms-target[None]).abs().argmin(0)
    rr=t.arange(len(base),device=base.device)
    shift=realized[idx,rr]
    ratio=norms[idx,rr]/target.clamp_min(1e-20)
    cosine=(shift*delta).sum(-1)/(shift.norm(dim=1)*target).clamp_min(1e-20)
    return (base.float()+shift).to(base.dtype),t.stack((target,ratio,cosine),dim=-1).cpu().tolist()


def noun_value(t,q,k,v,head,groups,valid,span):
    kv=head//groups
    scores=(q[:,head,-1:].float()*k[:,kv].float()).sum(-1)*128**-.5
    att=scores.masked_fill(~valid,-t.inf).softmax(-1)*span
    return t.einsum('ns,nsd->nd',att,v[:,kv].float())


def compute():
    import torch
    import real_object_color_native as native
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    t=torch
    plan=read(OUT/'protocol.json')
    design=plan['analysis']['selection']
    qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    if (file_sha(Path(__file__))!=plan['entrypoint_sha256'] or file_sha(qp)!=plan['dataset']['questions_file_sha256'] or
            read(OUT/'researcher-decision.json')!=design['permission'] or design['permission']['decision']!=APPROVAL or
            not t.cuda.is_available() or not t.cuda.is_bf16_supported()):
        raise ValueError('Code, materials, approval or CUDA failed')
    qs=lines(qp)
    work=Path(os.environ['AI2050_TEST_WORK_DIR'])
    extras=[]
    records=[]
    def persist():
        previous.write_jsonl(work/'case_results.jsonl',records)
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=extras))
    for name in ('proposal.json','researcher-decision.json','centre-search.json'):
        shutil.copyfile(OUT/name,work/name)
        extras.append(dict(path=name,role='reproducibility',retention='core'))
    persist()
    start=monotonic()
    picks={e['block']:(j,e['head']) for j,e in enumerate(design['heads'])}
    print('Starting 0/40 native blocks, 176 prompts; 720 second cap.',flush=True)
    with GpuLease(),t.inference_mode():
        m=bounded_engine(Engine)()
        try:
            components=t.stack([m.model.lm_head.weight[ids].float().mean(0) for ids in design['choices']])
            dirs=(components-components.mean(0))*m.decoder.norm.weight.float()
            chunks=[]
            for off in range(0,len(qs),12):
                c=native.setup(m,qs[off:off+12])
                c['x']={'clean':c['x']['native']}
                c.update(writes=np.zeros((12,8,11)),dose={},receiver={},exact=True)
                c['positions']=(c['valid'].cumsum(-1)-1).masked_fill(~c['valid'],0)
                c['mask']=c['valid'][:,None,None,:]&t.ones((64,64),device='cuda',dtype=t.bool).tril()
                chunks.append(c)
            for b in range(40):
                if monotonic()-start>LIMIT-12:
                    raise TimeoutError('GPU time reserve reached')
                with m.block(b) as layer:
                    for c in chunks:
                        old=c['x']
                        new={}
                        padded=c['qs']+[c['qs'][-1]]*(12-len(c['qs']))
                        for arm in (('clean','blocked','control') if b>=min(picks) else ('clean',)):
                            h=old.get(arm,old['clean']).cuda()
                            q,k,v=m.qkv(layer,h,m.rope(h,c['positions']))
                            z=m.attention(layer,q,k,v,c['mask']).reshape_as(h).contiguous()
                            post=h+layer.self_attn.o_proj(z)
                            if b in picks:
                                j,head=picks[b]
                                sl=slice(head*128,(head+1)*128)
                                if arm in ('clean','blocked'):
                                    val=noun_value(t,q,k,v,head,m.groups,c['valid'],c['span'])
                                    original=z[:,-1,sl].clone()
                                    z[:,-1,sl]=(original.float()-val).to(z.dtype)
                                    if arm=='clean':
                                        weights=dirs@layer.self_attn.o_proj.weight[:,sl].float()
                                        c['writes'][:,j]=(val@weights.T).cpu().numpy()
                                        z[:,-1,sl]=original
                                        restored=h+layer.self_attn.o_proj(z)
                                        c['exact'] &= t.equal(restored,post)
                                        if not c['exact']:
                                            raise ValueError('Restoring original attention value changed the residual')
                                        post=restored
                                    else:
                                        before=post[:,-1].float()
                                        post=h+layer.self_attn.o_proj(z)
                                        delta=post[:,-1].float()-before
                                else:
                                    post[:,-1],c['dose'][str(b)]=rotate_control(t,post[:,-1],delta)
                            n=layer.post_attention_layernorm(post)
                            a=layer.mlp.act_fn(layer.mlp.gate_proj(n))*layer.mlp.up_proj(n)
                            y=post+layer.mlp.down_proj(a)
                            if arm=='clean' and b in (0,39) and not t.equal(y,m.residual(layer,h,z)):
                                raise ValueError('Native end-to-end decomposition does not replay')
                            if b==39 and arm in ('clean','blocked'):
                                groups=t.as_tensor([design['groups'].get(p['expected'],design['groups']['green']) for p in padded],device='cuda')
                                rr=t.arange(12,device='cuda')[:,None]
                                aa=a[rr,-1,groups].clone()
                                c['receiver'][arm]=aa.float().cpu().numpy()
                                if arm=='clean':
                                    clean_a=aa
                                else:
                                    use=t.tensor([p['expected'] in design['groups'] for p in padded],device='cuda')[:,None]
                                    a[rr,-1,groups]=t.where(use,clean_a,aa)
                                    rescued=(post+layer.mlp.down_proj(a))[:,-1]
                                    ctrl,c['dose']['rescue']=rotate_control(t,y[:,-1],rescued.float()-y[:,-1].float())
                                    new['rescue']=rescued.contiguous().cpu()
                                    new['rescue_control']=ctrl.contiguous().cpu()
                            new[arm]=(y[:,-1].contiguous() if b==39 else y).cpu()
                        c['x']=new
                if b%4==0 or b==39:
                    progress('Noun path block, rotation and native MLP rescue',b+1,40,start,m)
            for j,c in enumerate(chunks):
                raw={}
                n=len(c['qs'])
                for arm,state in c['x'].items():
                    logits=m.logits(state.cuda())
                    if logits.dtype!=t.bfloat16 or not t.isfinite(logits).all().item():
                        raise ValueError('Invalid full-vocabulary field')
                    raw[arm]=logits[:n].contiguous().view(t.uint16).cpu().numpy()
                # Restored states were compared bit-for-bit to their clean counterparts at
                # every edited site and propagated by the same subsequent deterministic map.
                raw['restored']=raw['clean']
                filename=f'native-{j:02d}.npz'
                np.savez_compressed(work/filename,ids=[p['case_id'] for p in c['qs']],writes=c['writes'][:n],
                    clean_A=c['receiver']['clean'][:n],blocked_A=c['receiver']['blocked'][:n],**raw)
                extras.append(dict(path=filename,role='native_field',retention='important'))
                for i,p in enumerate(c['qs']):
                    arms={}
                    for arm,bits in raw.items():
                        v=(bits[i].astype(np.uint32)<<16).view(np.float32).astype(float)
                        arms[arm]=dict(top=int(v.argmax()),scores=[float(logsumexp(v[ids])) for ids in design['choices']])
                    features=c['writes'][i]
                    pred=np.asarray(design['output_center'])+np.einsum('hc,h->c',features-np.asarray(design['centers']),[x['gain'] for x in design['heads']])
                    records.append(dict(case_id=p['case_id'],noun=p['noun'],frame=p['frame'],reference=p['expected'],arms=arms,
                        receiver_applicable=p['expected'] in design['groups'],prediction=pred.tolist(),restore_sites_equal=c['exact'],
                        local_doses={k:v[i] for k,v in c['dose'].items()}))
                persist()
        finally:
            m.close()
    report=summarize(qs,records,design)
    save(work/'conclusion.json',report|dict(terminal='completed',elapsed_seconds=monotonic()-start))


def summarize(qs,rows,design):
    if [r['case_id'] for r in rows]!=[q['case_id'] for q in qs] or len(qs)!=176:
        raise ValueError('Missing observations')
    first_hits=0
    peak=0.
    for q,r in zip(qs,rows):
        clean=r['arms']['clean']
        first_hits+=clean['top']==q['archived_first']
        v=np.asarray(clean['scores'])
        peak=max(peak,float(np.max(np.abs(v-v.mean()-q['archived_centered']))))
    cal=bool(first_hits>=.98*len(qs) and peak<=.51 and all(r['restore_sites_equal'] for r in rows))
    cells={}
    predictions={}
    for frame in (0,1):
        pairs=[(q,r) for q,r in zip(qs,rows) if q['frame']==frame]
        y=np.array([r['arms']['clean']['scores'] for q,r in pairs])
        y-=y.mean(1,keepdims=True)
        z=np.array([r['prediction'] for q,r in pairs])
        e=np.abs(z-y).mean(1)
        baselines={}
        for method in ('mean','embedding','spelling'):
            other=np.array([q['baselines'][method] for q,r in pairs])
            error=np.abs(other-y).mean(1)
            baselines[method]=transfer.compare(e,error)|dict(mae=float(error.mean()))
        predictions[str(frame)]=dict(n=len(y),mae=float(e.mean()),baselines=baselines,
            model_pool_hits=int((y.argmax(1)==z.argmax(1)).sum()),
            unrestricted_hits=sum(r['arms']['clean']['top'] in design['choices'][i] for (q,r),i in zip(pairs,z.argmax(1))),
            passed=cal and all(v['passed'] for v in baselines.values()))
        for color in ('gray','green'):
            selected=[r for q,r in pairs if r['reference']==color]
            idx=COLORS.index(color)
            stats={}
            for metric in ('source','rescue'):
                all_values=[]
                values=[]
                matched=0
                margin_changes=[]
                flips=0
                for r in selected:
                    arms=r['arms']
                    rival=max((k for k in range(11) if k!=idx),key=lambda k:arms['clean']['scores'][k])
                    margins={arm:s['scores'][idx]-s['scores'][rival] for arm,s in arms.items()}
                    val=(margins['control']-margins['blocked'] if metric=='source' else margins['rescue']-margins['rescue_control'])
                    margin_changes.append(margins['clean']-margins['blocked'] if metric=='source' else margins['rescue']-margins['blocked'])
                    flips+=(arms['clean']['top']!=arms['blocked']['top'] if metric=='source' else arms['blocked']['top']!=arms['rescue']['top'])
                    all_values.append(val)
                    ds=[d for k,d in r['local_doses'].items() if k!='rescue' or metric=='rescue']
                    if all(size>=.01 and .9<=ratio<=1.1 and abs(cos)<=.15 for size,ratio,cos in ds):
                        values.append(val)
                        matched+=1
                effect=np.asarray(values)
                wins=int((effect>0).sum())
                nonzero=int(np.count_nonzero(effect))
                p=min(1.,8*binomtest(wins,nonzero,.5,alternative='greater').pvalue) if nonzero else 1.
                median=float(np.median(effect)) if len(effect) else None
                stats[metric]=dict(n=len(selected),matched=matched,positive=wins,adjusted_p=p,matched_median=median,
                    all_median=float(np.median(all_values)),uncontrolled_median=float(np.median(margin_changes)),top_flips=flips,
                    passed=bool(cal and matched>=max(16,.8*len(selected)) and median is not None and median>=.1 and p<=.05))
            cells[f'{color}-{frame}']=stats
    return dict(rows=len(rows),distinct_objects=len(set(q['noun'] for q in qs)),reference_counts=dict(Counter(q['expected'] for q in qs if q['frame']==0)),
        same_original_first=first_hits,max_centered_logit_error=peak,calibration_passed=cal,predictions=predictions,cells=cells,
        mediation_passed=all(v['passed'] for cell in cells.values() for v in cell.values()))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='launch':
        raise SystemExit(launch())
    if mode=='worker':
        try:
            subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'compute'],timeout=LIMIT,check=True)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as err:
            work=Path(os.environ['AI2050_TEST_WORK_DIR'])
            save(work/'conclusion.json',dict(terminal='interrupted',reason=type(err).__name__))
            raise
    elif mode=='compute':
        compute()
    else:
        raise ValueError('Unknown stage')
