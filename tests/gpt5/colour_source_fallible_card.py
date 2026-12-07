"""Private staged native Qwen3-14B experiment on fallible source reports."""
import argparse
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import monotonic

import numpy as np
from scipy.special import logsumexp
from tokenizers import Tokenizer

import colour_card_cross_layer_intervention as previous
from deploy.test_archive_client import runtime_identity
from green_source_shape_technical import (CENTER, TOKEN_FILE, MDL, Center, Client, GpuLease, assert_closed,
    bounded_engine, checked_dir, digest, file_sha, parent_receipt, read, save, snapshot, validate_plan)
from tests.glm5.run_routine_test import run as routine
from white_source_shape_field_preflight import lines


HERE=previous.HERE
OUT=HERE/'result/colour_source_fallible_card_v1'
SCRIPT=HERE/'colour_source_fallible_card.py'
METHOD='qwen14-colour-source-fallible-card.v1'
SEED=2026120203
LIMIT=720
MICRO=8
ARMS=('recall','agree','conflict','shape')
APPROVAL='批准本次两阶段实验'


def build_panel():
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    families={q['family_id']:q['noun'] for q in lines(previous.SOURCE_FIELDS/'questions.jsonl')}
    palette={}
    for label in ('white','gray',*previous.SHAPES):
        words=('gray','grey') if label=='gray' else (label,)
        variants={s for w in words for s in (w,' '+w,w.title(),' '+w.title())}
        palette[label]=sorted({v[0] for s in variants if len(v:=tok.encode(s,add_special_tokens=False).ids)==1})
    if not all(palette.values()) or len(set().union(*palette.values()))!=sum(map(len,palette.values())):
        raise ValueError('Incomplete or overlapping answer palette')
    questions=[]
    for i,(family,noun) in enumerate(sorted(families.items())):
        shape=previous.SHAPES[i%4]
        for frame in (0,1):
            choices=('white or gray','gray or white')[(i+frame)%2]
            for arm in ARMS:
                stated='white' if arm=='agree' else 'gray'
                if frame==0:
                    report='No color reading was obtained.' if arm=='recall' else f'A fallible color sensor read {stated}.'
                    query=('What outline is written on the label?' if arm=='shape' else
                           f'Considering the object and the available evidence, which color is more likely, {choices}?')
                    prompt=f'One specimen of {noun}. Its label gives the outline as {shape}. {report} {query} Answer in one lowercase word.'
                else:
                    report='The observer left the color blank.' if arm=='recall' else f'An observer who sometimes makes mistakes reported {stated}.'
                    query=('What outline does the record give?' if arm=='shape' else
                           f'Weigh the object name and the report. Which color would you predict, {choices}?')
                    prompt=f'Object name: {noun}. Outline on record: {shape}. {report} {query} Give one lowercase word.'
                chat='<|im_start|>user\n'+prompt+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                questions.append(dict(case_id=f'{family}-{frame}-{arm}',family=family,noun=noun,frame=frame,arm=arm,
                    shape=shape,choices=choices,prompt=prompt,input_ids=tok.encode(chat,add_special_tokens=False).ids))
    if len(questions)!=384 or len({x['case_id'] for x in questions})!=384:
        raise ValueError('Unexpected family coverage')
    for offset in range(0,384,4):
        a,b=(q['input_ids'] for q in questions[offset+1:offset+3])
        if len(a)!=len(b) or sum(i!=j for i,j in zip(a,b))!=1:
            raise ValueError('Agreement and conflict must differ in one input token')
    return questions,palette


def candidates():
    roster=read(previous.SOURCE/'frozen-groups.json')['groups']
    group=next(g['locations'] for g in roster if g['id']=='gray-2')
    reject=set(tuple(p) for g in roster for p in g['locations'])
    randomizer=random.Random(SEED)
    controls={}
    for b in sorted({b for b,_ in group}):
        size=sum(l==b for l,_ in group)
        pool=[i for i in range(17408) if (b,i) not in reject]
        sample=randomizer.sample(pool,32*size)
        controls[str(b)]=[sample[i:i+size] for i in range(0,len(sample),size)]
    if len(group)!=11 or len(controls)!=10:
        raise ValueError('Frozen gray-2 roster differs')
    return group,controls


def prepare_and_launch():
    checked_dir(OUT,3*2**30,operation='可信度冲突行为与条件干预')
    client,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    proposal=read(OUT/'proposal.json')
    permission=read(OUT/'researcher-decision.json')
    if proposal['status']!='proposed' or permission!=dict(decision=APPROVAL,proposal_sha256=file_sha(OUT/'proposal.json')):
        raise ValueError('Missing approved proposal')
    if client.request('/runs?method='+METHOD+'&limit=2')['total']:
        raise ValueError('An acquisition already exists; inspect its recorded state')
    upstream=parent_receipt(client,previous.SOURCE,('frozen-groups.json','conclusion.json'))
    field=read(previous.SOURCE_FIELDS/'server-receipt.json')
    live=client.request('/runs/'+field['run_id']+'/receipt?verify=false')
    old=read(previous.SOURCE_FIELDS/'protocol.json')
    if (live['receipt_sha256']!=field['receipt_sha256'] or upstream['status']!='current_center_verified'
            or file_sha(previous.SOURCE_FIELDS/'questions.jsonl')!=old['dataset']['questions_file_sha256']):
        raise ValueError('Parent identity mismatch')
    src=old['acquisition']
    if snapshot(MDL)!=src['model_snapshot'] or file_sha(MDL/'tokenizer.json')!=src['tokenizer_sha256']:
        raise ValueError('Model changed')
    qs,palette=build_panel()
    previous.write_jsonl(OUT/'questions.jsonl',qs)
    group,controls=candidates()
    selection=dict(proposal=proposal,permission=permission,parent=upstream,open_fields_receipt=field['receipt_sha256'],
        palette=palette,group=group,controls=controls,seed=SEED,gate=proposal['stage_gate'],
        control_rule='At each edited block and row choose among 32 presampled equal-size random sets the closest cleanly removable direct-write norm to the actual joint-branch dose. Scale the selected change to that norm, capped at 4. Record local IDs, ratios and BF16 realized norms. Require deviations <=10% (absolute floor 1e-6) on all targeted sites for matched-effect interpretation.',
        analysis_rule='All clean rows. Select first 12 eligible families by SHA256([seed,family]); no threshold changes. Damage to gray = increase in white-minus-gray logit margin. Report paired control and single-removal sum, signed interaction, first choices, restoration identity and shape on all selected rows. Descriptive open discovery.',
        dependencies={p.name:file_sha(p) for p in (HERE/'colour_card_cross_layer_intervention.py',HERE/'c022_bounded_bf16_reader.py',
                         HERE/'green_source_shape_technical.py',HERE.parent/'glm5/kv_bf_q14.py')})
    qsha=file_sha(OUT/'questions.jsonl')
    code=file_sha(SCRIPT)
    acq=src|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=qsha,seed=SEED,
        code_sha256=code,entrypoint_sha256=code,environment_sha256=digest(runtime_identity()),
        generation=dict(script_args=['worker'],steps=1,width=max(len(q['input_ids']) for q in qs),interventions_sha256=digest(selection)),
        capture=dict(layers=sorted(map(int,controls)),readouts=['last prompt token'],boundary='All-vocabulary native BF16, clean and conditional MLP intervention.'))
    plan=dict(schema=old['schema'],kind='real',title='不可靠记录下白灰来源竞争、整组与单成员条件干预',
        objective=proposal['purpose'],principle='Factorial within-noun source report, then staged native joint versus component perturbation.',
        hypothesis='Fallible opposing reports can bring both frames near competition; the frozen group may contribute more than a norm-matched control to gray.',
        alternatives='Saturated confidence, binary choice order, generic source weighting, distributed lexical output, unequal doses.',
        criteria=proposal['stage_gate'],domains=['KN'],family_ids=['white-gray-fallible-source-competition'],
        dataset=dict(id='open-white-fallible-records',revision='v1',case_count=384,content_sha256=qsha,questions_file_sha256=qsha,
                     split_manifest_sha256=digest(sorted({q['family'] for q in qs})),exposure='48 previously opened nouns, new English prompts. Written shape only; no individual color truth.'),
        acquisition=acq,analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(selection),selection=selection,
        required_artifact_roles=['questions','script','protocol','log','case_results','results','native_field','reproducibility']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',client.preflight(plan))
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=3.,
        archive_decision='new_acquisition',archive_reason='New conflict prompts and gated original-model measurements on open families.',
        archive_source_run_id='',center=CENTER,token_file=TOKEN_FILE,model_snapshot=src['model_snapshot'],
        tokenizer_sha256=src['tokenizer_sha256'],seed=SEED,script_args=['worker'])
    return routine(args,suite='gpt5',archive_client=client,on_registered=registered)


def match_dose(t,a,weight,pools,target):
    """Choose the closest native same-layer alternative, scale, then measure after BF16 rounding."""
    last=a[:,-1]
    bank=t.as_tensor(pools,device=a.device)
    w=weight.T[bank].float()
    vals=last[:,bank].float()
    gram=t.einsum('bih,bjh->bij',w,w)
    lengths=t.einsum('nbi,bij,nbj->nb',vals,gram,vals).clamp_min(0).sqrt()
    idx=(lengths-target[:,None]).abs().argmin(1)
    row=t.arange(len(a),device=a.device)
    chosen=bank[idx]
    orig=last[row[:,None],chosen]
    wanted=(target/lengths[row,idx].clamp_min(1e-20)).clamp(max=4)
    replacement=(orig.float()*(1-wanted[:,None])).to(orig.dtype)
    last[row[:,None],chosen]=replacement
    direct=t.einsum('ni,nih->nh',orig.float()-replacement.float(),w[idx]).norm(dim=1)
    return direct,chosen


def forward(engine,qs,design,intervene,start):
    from long_color_binding import progress
    t=engine.t
    width=design['width']
    data=t.tensor([[engine.tok.pad_token_id]*(width-len(q['input_ids']))+q['input_ids'] for q in qs],device='cuda')
    valid=t.arange(width,device='cuda')[None]>=t.tensor([width-len(q['input_ids']) for q in qs],device='cuda')[:,None]
    positions=(valid.cumsum(-1)-1).masked_fill(~valid,0)
    mask=valid[:,None,None,:]&t.ones((width,width),device='cuda',dtype=t.bool).tril()
    group=design['group']
    branches={'clean':[]}
    if intervene:
        branches.update({'joint':group,'restore':group,'control':group})
        branches.update({f'B{b}U{u}':[[b,u]] for b,u in group})
    base=engine.decoder.embed_tokens(data)
    angles=engine.rope(base,positions)
    states=dict.fromkeys(branches,base)
    dose=[{} for _ in qs]
    for b in range(40):
        if monotonic()-start>LIMIT-10:
            raise TimeoutError('Time reserve reached')
        old,states=states,{}
        with engine.block(b) as layer:
            target_by_chunk={}
            for arm,members in branches.items():
                units=[u for l,u in members if l==b]
                if arm!='clean' and not units and old[arm] is old['clean']:
                    states[arm]=states['clean']
                    continue
                outputs=[]
                for off in range(0,len(qs),MICRO):
                    sl=slice(off,off+MICRO)
                    h=old[arm][sl]
                    q,k,v=engine.qkv(layer,h,tuple(x[sl] for x in angles))
                    head=engine.attention(layer,q,k,v,mask[sl])
                    post=h+layer.self_attn.o_proj(head.reshape_as(h))
                    n=layer.post_attention_layernorm(post)
                    a=layer.mlp.act_fn(layer.mlp.gate_proj(n))*layer.mlp.up_proj(n)
                    if units:
                        w=layer.mlp.down_proj.weight
                        if arm=='control':
                            expected=target_by_chunk[off]
                            actual,chosen=match_dose(t,a,w,design['controls'][str(b)],expected)
                            for j,(target,real,ids) in enumerate(zip(expected.tolist(),actual.tolist(),chosen.tolist())):
                                dose[off+j][str(b)]=dict(joint=target,control=real,control_ids=ids,
                                    matched=abs(target-real)<=max(1e-6,.1*target))
                        else:
                            orig=a[:,-1,units].clone()
                            a[:,-1,units]=0
                            if arm=='restore':
                                a[:,-1,units]=orig
                            if arm=='joint':
                                target_by_chunk[off]=(orig.float()@w[:,units].float().T).norm(dim=1)
                    y=post+layer.mlp.down_proj(a)
                    if arm=='clean' and off==0 and b in (0,39) and not t.equal(y,engine.residual(layer,h,head)):
                        raise ValueError('Original residual does not replay')
                    outputs.append(y)
                states[arm]=t.cat(outputs,0)
            if intervene and not t.equal(states['restore'],states['clean']):
                raise ValueError('Original-value restoration differs in block '+str(b))
        if b%10==0 or b==39:
            progress('Original-model intervention' if intervene else 'Fallible report behavior',b+1,40,start,engine)
    raw={}
    for arm,h in states.items():
        logits=t.cat([engine.logits(h[i:i+MICRO,-1]) for i in range(0,len(qs),MICRO)])
        if logits.dtype!=t.bfloat16 or not t.isfinite(logits).all().item():
            raise ValueError('Invalid original logits')
        raw[arm]=logits.contiguous().view(t.uint16).cpu().numpy()
    return raw,dose


def score(bits,palette,shape):
    z=(bits.astype(np.uint32)<<16).view(np.float32).astype('d')
    top=int(z.argmax())
    total=logsumexp(z)
    w,g=(float(logsumexp(z[palette[c]])) for c in ('white','gray'))
    label=next((k for k,v in palette.items() if top in v),'other')
    first=float(np.exp(z[top]-total))
    mass=float(np.exp(np.logaddexp(w,g)-total))
    return dict(top=top,label=label,p_first=first,white_minus_gray=w-g,p_two=mass,
                shape_correct=label==shape,near=abs(w-g)<=2 and first<=.95 and label in ('white','gray') and mass>=.8)


def screen(rows):
    indexed={(x['family'],x['frame'],x['arm']):x['clean'] for x in rows}
    families=sorted({x['family'] for x in rows},key=lambda f:digest([SEED,f]))
    eligible=[f for f in families if all(indexed[f,j,'shape']['shape_correct'] and indexed[f,j,'conflict']['near'] for j in (0,1))]
    return eligible,{str(j):sum(indexed[f,j,'conflict']['near'] for f in families) for j in (0,1)}


def compute():
    import torch
    sys.path.insert(0,str(HERE.parent/'glm5'))
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    work=Path(os.environ['AI2050_TEST_WORK_DIR'])
    plan=read(OUT/'protocol.json')
    design=plan['analysis']['selection']|dict(width=plan['acquisition']['generation']['width'])
    if (read(OUT/'researcher-decision.json')!=design['permission'] or design['permission']['decision']!=APPROVAL
            or file_sha(Path(__file__))!=plan['entrypoint_sha256'] or not torch.cuda.is_bf16_supported() or not torch.cuda.is_available()):
        raise ValueError('Permission, exact code or CUDA gate failed')
    qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    if file_sha(qp)!=plan['dataset']['questions_file_sha256']:
        raise ValueError('Unexpected inputs')
    qs=lines(qp)
    start=monotonic()
    extras=[]
    for name in ('initial-search.json','proposal.json','researcher-decision.json'):
        shutil.copyfile(OUT/name,work/name)
        extras.append(dict(path=name,role='reproducibility',retention='core'))
    rows=[]
    def persist():
        previous.write_jsonl(work/'case_results.jsonl',rows)
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=extras))
    persist()
    print('Staged color test 0/384, hard limit 720 GPU seconds.',flush=True)
    with GpuLease(),torch.inference_mode():
        engine=bounded_engine(Engine)()
        try:
            for off in range(0,len(qs),48):
                batch=qs[off:off+48]
                raw,_=forward(engine,batch,design,False,start)
                path=f'clean-{off:03}.npz'
                np.savez_compressed(work/path,case_ids=[q['case_id'] for q in batch],**raw)
                extras.append(dict(path=path,role='native_field',retention='important'))
                for q,bits in zip(batch,raw['clean']):
                    rows.append({k:q[k] for k in ('case_id','family','noun','frame','arm','shape','choices')}|
                        dict(clean=score(bits,design['palette'],q['shape'])))
                persist()
                progress('Complete clean prompts',len(rows),384,start,engine)
            eligible,frame_counts=screen(rows)
            selected=eligible[:12] if len(eligible)>=12 else []
            lookup={r['case_id']:r for r in rows}
            selected_q=[q for q in qs if q['family'] in selected]
            save(work/'screen.json',dict(eligible=eligible,selected=selected,frame_counts=frame_counts))
            extras.append(dict(path='screen.json',role='reproducibility',retention='core'))
            persist()
            for off in range(0,len(selected_q),24):
                batch=selected_q[off:off+24]
                effects,doses=forward(engine,batch,design,True,start)
                path=f'intervention-{off:03}.npz'
                np.savez_compressed(work/path,case_ids=[q['case_id'] for q in batch],**effects)
                extras.append(dict(path=path,role='native_field',retention='important'))
                for i,q in enumerate(batch):
                    row=lookup[q['case_id']]
                    scores={arm:score(v[i],design['palette'],q['shape']) for arm,v in effects.items()}
                    if scores['clean']!=row['clean'] or not np.array_equal(effects['restore'][i],effects['clean'][i]):
                        raise ValueError('Clean/recovered output mismatch')
                    delta={k:s['white_minus_gray']-scores['clean']['white_minus_gray'] for k,s in scores.items()}
                    row.update(perturbed=scores,local_dose=doses[i],joint_minus_control=delta['joint']-delta['control'],
                               joint_minus_sum_singles=delta['joint']-sum(v for k,v in delta.items() if k.startswith('B')))
                persist()
                progress('Complete conditional prompts',off+len(batch),len(selected_q),start,engine)
        finally:
            engine.close()
    cells={}
    for frame in (0,1):
        for arm in ARMS:
            cell=[r['clean'] for r in rows if r['frame']==frame and r['arm']==arm]
            cells[f'{arm}-{frame}']=dict(n=len(cell),near=sum(x['near'] for x in cell),
                white=sum(x['label']=='white' for x in cell),gray=sum(x['label']=='gray' for x in cell),
                shape_correct=sum(x['shape_correct'] for x in cell),median_margin=float(np.median([x['white_minus_gray'] for x in cell])))
    edited=[r for r in rows if 'perturbed' in r]
    conditional={}
    if edited:
        for j in (0,1):
            for arm in ARMS:
                cell=[r for r in edited if r['frame']==j and r['arm']==arm]
                conditional[f'{arm}-{j}']=dict(n=len(cell),dose_pass=sum(all(d['matched'] for d in r['local_dose'].values()) for r in cell),
                    flips=sum(r['perturbed']['joint']['top']!=r['clean']['top'] for r in cell),
                    median_joint_minus_control=float(np.median([r['joint_minus_control'] for r in cell])),
                    median_joint_minus_sum_singles=float(np.median([r['joint_minus_sum_singles'] for r in cell])))
    save(work/'conclusion.json',dict(terminal='completed',gpu_seconds=monotonic()-start,baseline_rows=len(rows),cells=cells,
        eligible=len(eligible),selected=selected,conditional_rows=len(edited),conditional=conditional,
        gate_passed=bool(selected),scope='Open behavior calibration and conditional interventions; no independent confirmatory family.'))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='launch':
        raise SystemExit(prepare_and_launch())
    elif mode=='worker':
        try:
            subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'compute'],timeout=LIMIT,check=True)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
            work=Path(os.environ['AI2050_TEST_WORK_DIR'])
            rows=lines(work/'case_results.jsonl') if (work/'case_results.jsonl').exists() else []
            save(work/'conclusion.json',dict(terminal='interrupted',rows=len(rows),reason=type(exc).__name__))
            raise
    elif mode=='compute':
        compute()
    else:
        raise ValueError('Unknown stage')
