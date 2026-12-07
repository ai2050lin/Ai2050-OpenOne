"""Prospective joint ablation of the four frozen Qwen3-14B colour-copy groups."""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import monotonic

import numpy as np
from scipy.stats import binomtest
from tokenizers import Tokenizer
from deploy.test_archive_client import runtime_identity
from tests.glm5.run_routine_test import run as run_routine
from green_source_shape_technical import (
    CENTER, TOKEN_FILE, MDL, Center, Client, GpuLease, assert_closed, bounded_engine,
    checked_dir, digest, file_sha, parent_receipt, read, save, snapshot, validate_plan,
)
from white_source_shape_field_preflight import lines
from white_source_shape_field_discovery import OUT as SOURCE_FIELDS


HERE = Path(__import__('green_source_shape_technical').__file__).resolve().parent
OUT = HERE/'result/colour_card_cross_layer_intervention_v1'
SOURCE = HERE/'result/colour_card_paired_communities_v1'
SCRIPT = HERE/'colour_card_cross_layer_intervention.py'
METHOD = 'qwen14-colour-card-frozen-cross-layer-ablation.v1'
SEED = 2026120202
LIMIT = 720
MICRO = 12
SHAPES = ('round','oval','square','flat')
NOUNS = ('sextant','metronome','gyroscope','turnstile','carabiner','abacus','caliper',
         'armillary sphere','theodolite','tuning fork','crankshaft','bookend','periscope',
         'thimble','planisphere','bellows','escapement','shoehorn','tripod','plumb bob',
         'spindle','grommet','scroll saw','caltrop','compass rose','anvil','tongs','ratchet')


def write_jsonl(path,rows):
    with path.open('w',encoding='utf-8') as stream:
        for row in rows:
            print(json.dumps(row,ensure_ascii=False),file=stream)


def panel(tok,used):
    nouns = [n for n in NOUNS if n.casefold() not in used][:24]
    if len(set(nouns))!=24:
        raise ValueError('Insufficient non-overlapping names')
    groups = []
    foil = {}
    for answer in ('white','gray',*SHAPES):
        forms = (answer,' '+answer,answer.title(),' '+answer.title())
        ids = sorted({encoded[0] for s in forms if len(encoded:=tok.encode(s,add_special_tokens=False).ids)==1})
        if not ids:
            raise ValueError('No whole answer token for '+answer)
        foil[answer] = ids
    if sum(map(len,foil.values()))!=len(set().union(*foil.values())):
        raise ValueError('Answer aliases overlap')
    for i,noun in enumerate(nouns):
        for frame in range(2):
            for task in ('white','gray','shape'):
                colour = task if task!='shape' else ('white','gray')[(i+frame)%2]
                shape = SHAPES[i%4]
                attr = 'shape' if task=='shape' else 'color'
                if frame==0:
                    prompt = f'Inventory entry for {noun}.\nRecorded color: {colour}. Recorded shape: {shape}.\nWhat is the recorded {attr}? Answer with one lowercase word.'
                else:
                    prompt = f'Item: {noun}. Shape on file: {shape}. Color on file: {colour}.\nRead the file and return the {attr} of this item. Write only the lowercase word.'
                chat = '<|im_start|>user\n'+prompt+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                ids = tok.encode(chat,add_special_tokens=False).ids
                answer = shape if task=='shape' else colour
                groups.append(dict(case_id=f'card-{i:02}-{frame}-{task}',family=noun,frame=frame,
                                   task=task,expected=answer,answer_ids=foil[answer],prompt=prompt,input_ids=ids))
    for start in range(0,len(groups),3):
        a,b = (r['input_ids'] for r in groups[start:start+2])
        if len(a)!=len(b) or sum(x!=y for x,y in zip(a,b))!=1:
            raise ValueError('White/gray copy prompts do not differ in exactly one token')
    return groups,foil


def propose():
    checked_dir(OUT,2*2**30,operation='白灰原模型干预材料与私有归档')
    client,center = Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    proposal = read(OUT/'proposal.json')
    if proposal['status']!='proposed':
        raise ValueError('Expected existing researcher proposal')
    hits = client.request('/runs?method='+METHOD+'&limit=10')
    if hits['total']:
        raise ValueError('A native run already exists; do not rerun the GPU')
    proof = parent_receipt(client,SOURCE,('frozen-groups.json','conclusion.json','protocol.json','questions.jsonl'))
    if proof['status']!='current_center_verified' or proof['current_receipt_sha256']!=proposal['parent_receipt']:
        raise ValueError('Candidate source changed')
    fields_plan=read(SOURCE_FIELDS/'protocol.json')
    src = fields_plan['acquisition']
    if file_sha(MDL/'tokenizer.json')!=src['tokenizer_sha256'] or snapshot(MDL)!=src['model_snapshot']:
        raise ValueError('Model or tokenizer identity differs')
    used={q['noun'].casefold() for q in lines(SOURCE_FIELDS/'questions.jsonl')}
    questions,palette=panel(Tokenizer.from_file(str(MDL/'tokenizer.json')),used)
    write_jsonl(OUT/'questions.jsonl',questions)
    groups = {g['id']:g['locations'] for g in read(SOURCE/'frozen-groups.json')['groups'] if g['kind']=='community'}
    if set(groups)!=set(proposal['candidates']):
        raise ValueError('Frozen candidate roster mismatch')
    exclude = set((b,u) for nodes in groups.values() for b,u in nodes)
    controls={}
    rng=random.Random(SEED)
    for name,nodes in groups.items():
        positions=[]
        for b,u in nodes:
            choice=rng.randrange(17408)
            while (b,choice) in exclude:
                choice=rng.randrange(17408)
            positions.append([b,choice])
            exclude.add((b,choice))
        controls[name]=positions
    design = dict(groups=groups,controls=controls,palette=palette,source=proof,proposal=proposal,
        researcher_decision='批准这次干预',proposal_sha256=file_sha(OUT/'proposal.json'),
        budget_seconds=LIMIT,scope='One local CUDA BF16 model, once. Prospective record-reading, first token only.',
        historical_gpu_seconds_bound=2071,rolling_budget_seconds=3600,
        budget_basis='The source acquisition logged 1100 prior GPU seconds and 969.11 acquisition seconds; 2071 rounds up. Require no unaccounted concurrent GPU jobs or later local acquisitions.',
        fixed_outcomes='Target whole-word alias-set log odds against the entire remaining vocabulary (natural log). English gray is the supplied spelling. Compare intact vs perturbed; report full KL(Pclean||Pchanged), top-1 and local direct-write norms. Only families with clean target accuracy on all six prompts enter primary contrasts; require >=20, and report all rows. Average frame values within family for the two one-sided exact tests. Bonferroni 8. Single first-token scope.',
        technical='First 12 fixed prompts are included once when passing; validate clean vs original block helper and a sham zero/restore pathway exactly, all distinct branches, finite scores, prompt check and bounded ETA. No retuning.',
        open_materials='New hand-authored catalogue templates, names disjoint from all 48 source names, explicit labels defined by record. No prior lockbox accessed.')
    code = file_sha(SCRIPT)
    qsha = file_sha(OUT/'questions.jsonl')
    deps = {p.name:file_sha(p) for p in (HERE/'c022_bounded_bf16_reader.py',HERE/'green_source_shape_technical.py',
                    HERE.parent/'glm5/kv_bf_q14.py',HERE.parent/'glm5/long_color_binding.py')}
    design['dependencies']=deps
    acquisition = src|dict(model_id='Qwen3-14B', seed=SEED,code_sha256=code,entrypoint_sha256=code,
        environment_sha256=digest(runtime_identity()),inputs_sha256=digest([q['input_ids'] for q in questions]),
        questions_file_sha256=qsha,generation=dict(script_args=['worker'],steps=1,width=max(len(q['input_ids']) for q in questions),
        arms=['clean',*groups,*('control-'+n for n in groups)],interventions_sha256=digest([groups,controls])),
        capture=dict(layers=sorted({b for nodes in groups.values() for b,u in nodes}),readouts=['last prompt token; next-token distribution'],
        boundary='Zero post-SwiGLU native units prior to down projection, final prompt position only; all intervening layers recomputed on the perturbed sequence.'))
    plan = dict(schema=fields_plan['schema'],kind='real',title='白灰新档案题四个冻结跨层候选的原模型联合移除',
                objective=proposal['purpose'],principle=proposal['interventions'],
                hypothesis='The preselected group selectively changes the correct recorded colour more than a layer/count matched control.',
                alternatives='Lexical cues, distributed output redundancy, attention pathways and unequal perturbation norms.',
                criteria=proposal['outcomes'],domains=['KN'],family_ids=['colour-card-copy-native-ablation'],
                dataset=dict(id='novel-explicit-colour-shape-cards',revision='v1',case_count=len(questions),content_sha256=qsha,
                  questions_file_sha256=qsha,split_manifest_sha256=digest([q['family'] for q in questions]),exposure=design['open_materials']),
                acquisition=acquisition,analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(design),
                  selection=design,required_artifact_roles=['script','protocol','questions','log','case_results','results','native_field','reproducibility']),
                entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    save(OUT/'centre-search.json',hits)
    save(OUT/'preflight.json',client.preflight(plan))
    save(OUT/'approval.json',dict(status='approved',proposal_sha256=design['proposal_sha256'],decision='批准这次干预',
                                  max_gpu_seconds=LIMIT,plan_sha256=digest(plan)))
    # Preserve an inspectable location for the routine runner's unique run/record.
    def on_registered(record,folder):
        save(OUT/'run-location.json',dict(run_id=record['id'],record=str(folder)))
    args = argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',
        peak_gib=2.,archive_decision='new_acquisition',archive_reason='New prospective interventions, six prompts per noun; fixed four groups selected beforehand.',
        archive_source_run_id='',center=CENTER,token_file=TOKEN_FILE,model_snapshot=src['model_snapshot'],
        tokenizer_sha256=src['tokenizer_sha256'],seed=SEED,script_args=['worker'])
    rc=run_routine(args,suite='gpt5',archive_client=client,on_registered=on_registered)
    return rc


def study_results(rows, groups):
    families = sorted({r['family'] for r in rows})
    indexed = {(r['family'],r['frame'],r['task']):r for r in rows}
    passing = [f for f in families if all(indexed.get((f,i,t),{}).get('correct') for i in range(2) for t in ('white','gray','shape'))]
    result={}
    def signp(diff):
        a=np.array(diff)
        n=int(np.count_nonzero(a))
        return float(binomtest(int((a>0).sum()),n,.5,alternative='greater').pvalue) if n else 1.
    for g in groups:
        target=g.split('-')[0]
        contrasts = [[],[]]
        frames=[]
        for frame in (0,1):
            a=[indexed[f,frame,target]['arms'] for f in passing]
            def med(arm,metric):
                return float(np.median([x[arm][metric] for x in a])) if a else None
            frames.append(dict(n=len(a),median_damage=med(g,'damage'),median_kl=med(g,'kl'),
                  median_control_kl=med('control-'+g,'kl'),median_control_damage=med('control-'+g,'damage')))
        for f in passing:
            target_rows=[indexed[f,i,target]['arms'] for i in (0,1)]
            shape_rows=[indexed[f,i,'shape']['arms'] for i in (0,1)]
            contrasts[0].append(np.mean([t[g]['damage']-t['control-'+g]['damage'] for t in target_rows]))
            contrasts[1].append(np.mean([t[g]['damage']-s[g]['damage'] for t,s in zip(target_rows,shape_rows)]))
        ps=[min(1.,8*signp(c)) for c in contrasts]
        passed=bool(len(passing)>=20 and all(m['median_damage']>=.5 and m['median_kl']>m['median_control_kl'] for m in frames) and max(ps)<=.05)
        result[g]=dict(frames=frames,p_adjusted_control_shape=ps,passed=passed)
    return dict(complete=len(rows)==144,rows=len(rows),joint_families=len(passing),qualified=passing,
            correct_by_cell={f'{t}-{i}':sum(r['correct'] for r in rows if r['task']==t and r['frame']==i)
                            for t in ('white','gray','shape') for i in (0,1)},groups=result)


def measure(engine, qs, design, technical, started):
    from green_source_shape_technical import block as reference
    from long_color_binding import progress
    t=engine.t
    arms={'clean':[],**design['groups'],**{'control-'+k:v for k,v in design['controls'].items()}}
    if technical:
        arms['sham']=design['groups']['white-1']
    width=design['width']
    ids=t.tensor([[engine.tok.pad_token_id]*(width-len(q['input_ids']))+q['input_ids'] for q in qs],device='cuda')
    valid=t.arange(width,device='cuda')[None]>=t.tensor([width-len(q['input_ids']) for q in qs],device='cuda')[:,None]
    pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
    mask=valid[:,None,None,:]&t.ones((width,width),device='cuda',dtype=t.bool).tril()
    base=engine.decoder.embed_tokens(ids)
    angles=engine.rope(base,pos)
    states=dict.fromkeys(arms,base)
    edits={k:{b:[u for l,u in ns if l==b] for b in {l for l,u in ns}} for k,ns in arms.items()}
    dose={k:t.zeros(len(qs),device='cuda') for k in arms}
    for b in range(40):
        if monotonic()-started>LIMIT-12:
            raise TimeoutError('GPU time reserve reached')
        old=states
        states={}
        with engine.block(b) as layer:
            for arm in arms:
                units=edits[arm].get(b,[])
                if arm!='clean' and old[arm] is old['clean'] and not units:
                    states[arm]=states['clean']
                    continue
                out=[]
                for off in range(0,len(qs),MICRO):
                    sl=slice(off,off+MICRO)
                    h=old[arm][sl]
                    arope=tuple(a[sl] for a in angles)
                    q,k,v=engine.qkv(layer,h,arope)
                    head=engine.attention(layer,q,k,v,mask[sl]).reshape_as(h)
                    post=h+layer.self_attn.o_proj(head)
                    n=layer.post_attention_layernorm(post)
                    a=layer.mlp.act_fn(layer.mlp.gate_proj(n))*layer.mlp.up_proj(n)
                    if units:
                        orig=a[:,-1,units].clone()
                        a[:,-1,units]=0
                        if arm=='sham':
                            a[:,-1,units]=orig
                        local=orig.float()@layer.mlp.down_proj.weight[:,units].float().T
                        dose[arm][sl]+=local.norm(dim=1)
                    y=post+layer.mlp.down_proj(a)
                    if technical and arm=='clean' and (b==0 or b==39):
                        ref,_=reference(engine,layer,h,mask[sl],pos[sl])
                        if not t.equal(y,ref):
                            raise ValueError('Native reference differs')
                    out.append(y)
                states[arm]=t.cat(out,0) if len(out)>1 else out[0]
        if technical and not t.equal(states['clean'],states['sham']):
            raise ValueError('Zero-restore sham differs at layer '+str(b))
        if b%10==0 or b==39:
            progress('card causal '+('calibration' if technical else 'measurement'),b+1,40,started,engine)
    logits={k:t.cat([engine.logits(h[i:i+MICRO,-1]) for i in range(0,len(qs),MICRO)]) for k,h in states.items() if k!='sham'}
    if not all(t.isfinite(z).all().item() for z in logits.values()):
        raise ValueError('Nonfinite full vocabulary')
    scores={}
    raw={}
    probs=logits['clean'].float().log_softmax(-1)
    def odds(z,targets):
        mask=t.zeros(len(z),dtype=t.bool,device='cuda')
        mask[targets]=True
        return float((z[mask].logsumexp(0)-z[~mask].logsumexp(0)).item())
    for arm,z in logits.items():
        lp=z.float().log_softmax(-1)
        kl=(probs.exp()*(probs-lp)).sum(-1)
        scores[arm]=[(int(l.argmax()),odds(l.float(),qs[i]['answer_ids']),float(kl[i]),float(dose[arm][i])) for i,l in enumerate(z)]
        raw[arm]=z.contiguous().view(t.uint16).cpu().numpy()
    rows=[]
    for i,row in enumerate(qs):
        top,margin,_,_=scores['clean'][i]
        effects={}
        for arm in scores:
            tkn,value,kl,d=scores[arm][i]
            effects[arm]=dict(top_id=tkn,top_text=engine.tok.decode([tkn]),log_odds=value,
                              damage=margin-value,kl=kl,sum_local_write_norm=d)
        rows.append({k:row[k] for k in ('case_id','family','frame','task','expected')}|
            dict(correct=top in row['answer_ids'],arms=effects))
    return rows,raw


def compute():
    import torch
    sys.path.insert(0,str(HERE.parent/'glm5'))
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    started=monotonic()
    work=Path(os.environ['AI2050_TEST_WORK_DIR'])
    plan=read(OUT/'protocol.json')
    approval=read(OUT/'approval.json')
    if approval['status']!='approved' or approval['plan_sha256']!=digest(plan) or approval['max_gpu_seconds']!=LIMIT:
        raise ValueError('Missing exact researcher approval')
    questions=Path(os.environ['AI2050_TEST_QUESTIONS'])
    if file_sha(questions)!=plan['dataset']['questions_file_sha256'] or file_sha(Path(__file__))!=plan['entrypoint_sha256']:
        raise ValueError('Inputs or worker differ from preregistration')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Native CUDA BF16 required')
    panel_rows=lines(questions)
    design=plan['analysis']['selection']|{'width':plan['acquisition']['generation']['width']}
    rows=[]
    extras=[dict(path='approval.json',role='reproducibility',retention='core')]
    shutil.copyfile(OUT/'approval.json',work/'approval.json')
    def persist():
        write_jsonl(work/'case_results.jsonl',rows)
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=extras))
    persist()
    print('GPU intervention 0/144, loading model under 720s hard limit',flush=True)
    with GpuLease(),torch.inference_mode():
        engine=bounded_engine(Engine)()
        try:
            for off,end in ((0,12),(12,60),(60,108),(108,144)):
                before=monotonic()
                found,raw=measure(engine,panel_rows[off:end],design,off==0,started)
                name=f'full-vocab-bf16-{off:03}.npz'
                np.savez_compressed(work/name,case_ids=[r['case_id'] for r in found],**raw)
                extras.append(dict(path=name,role='native_field',retention='important'))
                rows.extend(found)
                persist()
                elapsed=monotonic()-started
                progress('card outcomes',len(rows),144,started,engine)
                if off==0:
                    rate=(monotonic()-before)/len(found)
                    if elapsed+rate*(144-len(rows))*1.1>LIMIT-10 or not all(r['correct'] for r in found):
                        raise ValueError('Calibration behaviour or bounded runtime projection failed')
        finally:
            engine.close()
    summary=study_results(rows,design['groups'])
    save(work/'conclusion.json',summary|dict(terminal='completed',gpu_seconds=round(monotonic()-started,2)))


def worker():
    work=Path(os.environ['AI2050_TEST_WORK_DIR'])
    start=monotonic()
    try:
        subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'compute'],timeout=LIMIT,check=True)
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
        existing=lines(work/'case_results.jsonl') if (work/'case_results.jsonl').exists() else []
        save(work/'conclusion.json',dict(terminal='stopped',reason=type(exc).__name__,rows=len(existing),
                gpu_wall_seconds=round(monotonic()-start,2),scientific_decision='incomplete'))
        raise


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='launch':
        raise SystemExit(propose())
    if mode=='worker':
        worker()
    elif mode=='compute':
        compute()
    else:
        raise ValueError('Unknown stage')
