"""Fixed-shape physical recovery and train-only last-MLP attribution on real object names."""
from collections import Counter
from functools import partial
import json
import os
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').exists())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import real_object_color_atlas as first
from real_object_color_material import COLORS, write_lines
from real_object_color_scores import interval
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity,save
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan
from long_color_binding import checked_model_snapshot,progress

BASE=first.OUT
OUT=BASE/'native-recovery'
ENTRY=ROOT/'tests/gpt5/real_object_color_native.py'
PARENT=ROOT/'tests/gpt5/result/routine-work/run-8gjenu06'
BATCH=12
WIDTH=64
STAGES=['head','b36','b39','learned8','static8']
BRANCHES=['native','physical']+[v for key in STAGES for v in (key,key+'_ctrl')]+['rescue','rescue_ctrl']
RULES=dict(
    sample='Published CoDa Single, exclude exact lexical colour names. Prior test perturbations exposed; validation is untouched by interventions but its natural responses were collected. Distinct object IDs, both frames per object. Collect all training objects, require both train and each evaluated split independently >=16 objects, >=3 modal colors and >=50% natural full-vocabulary top1 per frame.',
    attribution='From training objects only: exact native final A and residual, FP32 local derivative of target grouped logit minus strongest rival through final RMSNorm and unembedding; score A_i times Wdown_i dot derivative. Average equal weight per question/within colour, then equal weight across target colours having >=3 distinct training objects. Freeze the top 8 globally positively ranked units and additionally the top 8 by mean absolute output-weight contrast to centered color prototype alone. Run identical groups for every object and frame without using its answer to choose units.',
    repair='All operations use [12,64,5120] native BF16 geometry per arm. No pooled-arm GEMM. Remove B26/H36 object sources or suppress B36/B39, learned group, static group at final token; rotate observed residual displacement 173 coordinates with alternating sign; restore original head and A before each output projection and compare output of all 40 blocks and whole vocabulary exactly. Compare joint rescue of old B36 and B39 clean units under head edit with sequentially matched rotated rescue.',
    criterion='Per arm and frame: >=16 and >=80% physically/dose-valid objects, residual >=0.01, ratio 0.90–1.10, exact native restoration, positive mean human-color margin control minus intervention and bootstrap 99% lower limit >0 in both frames. A new group counts replicated here only if both frames pass independently on both published validation and test. Report failed doses, lexical flips, independent baseline and full-wording differences. Effect does not establish uniqueness or broad ontology coverage.',
)


def versions():
    return first.versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}


def freeze():
    checked_dir(OUT,2*2**30,operation='真实物体固定形状复核')
    old=first.read(BASE/'plan.json')
    rows=[q for q in first.rows(BASE/'questions.jsonl') if first.groups(q)]
    assert all(len(q['input_ids'])<=WIDTH for q in rows)
    path=OUT/'questions.jsonl';write_lines(path,rows);code=versions();qs=file_sha(path)
    rule=RULES|dict(versions=code,old_receipt=first.read(PARENT/'server-receipt.json')['receipt_sha256'],shape=[BATCH,WIDTH],units=first.UNITS)
    plan=old|dict(title='真实物体色词命名：等计算形状恢复与原生 B39 训练集归因八单元',
        objective='在恢复可逐项核验的条件下，比较来自档案题和来自真实物体发现材料的原生候选。',
        principle=RULES['repair'],hypothesis='由独立训练物体归因冻结的八单元在两套留出真实物体上共同提高正确色相对竞争色的分差。',
        alternatives='档案候选仅有信息可读，输出矩阵直接给出的候选已足够，或无稳定因果增益。',criteria=RULES['criterion'],
        dataset=old['dataset']|dict(id='coda-single-native-recovery',content_sha256=qs,questions_file_sha256=qs,case_count=len(rows),
                                    split_manifest_sha256=digest([(q['split'],q['id'],q['frame']) for q in rows]),exposure=RULES['sample']),
        acquisition=old['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in rows]),questions_file_sha256=qs,code_sha256=digest(code),
            entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],greedy_steps=1,batch=BATCH,width=WIDTH),
            capture=old['acquisition']['capture']|dict(boundary=RULES['attribution']+' '+RULES['repair'])),
        analysis=dict(method_version='real-object-color-native-recovery.v1',selection=rule,code_sha256=digest(code),scoring_sha256=digest(rule),
                      required_artifact_roles=['native_field','questions','case_results','results']),entrypoint_sha256=file_sha(ENTRY))
    validate_plan(plan)
    save(OUT/'plan.json',plan)
    print(len(rows),digest(plan),flush=True)


def setup(m,rows):
    t=m.t; ids=t.full((BATCH,WIDTH),m.tok.pad_token_id,dtype=t.long,device='cuda')
    valid=t.zeros_like(ids,dtype=t.bool);span=t.zeros_like(valid)
    real=len(rows)
    for i,q in enumerate(rows+[rows[-1]]*(BATCH-real)):
        n=len(q['input_ids']);ids[i,-n:]=t.tensor(q['input_ids'],device='cuda');valid[i,-n:]=True
        span[i,[WIDTH-n+j for j in q['span']]]=True
    x=m.decoder.embed_tokens(ids).cpu()
    return dict(qs=rows,x={'native':x},valid=valid,span=span,doses={},equal=True,clean={})


def rank_scores(model,layer,chunk,aa,ys,choices):
    t=model.t
    unique=sorted(set(sum(choices,[])));ix=[[unique.index(i) for i in s] for s in choices]
    un=model.model.lm_head.weight[unique].float()
    gamma=model.decoder.norm.weight.float()
    n=len(chunk['qs']);y=ys[:n,-1].float()
    rr=(y.square().mean(-1,keepdim=True)+model.decoder.norm.variance_epsilon).rsqrt()
    logits=(y*rr*gamma)@un.T
    pooled=t.stack([logits[:,s].logsumexp(-1) for s in ix],-1)
    target=[COLORS.index(q['expected']) for q in chunk['qs']]
    pooled[t.arange(n),target]=-t.inf
    rival=pooled.argmax(-1).tolist()
    dirs=t.stack([logits[i,ix[a]].softmax(-1)@un[ix[a]]-logits[i,ix[b]].softmax(-1)@un[ix[b]]
                  for i,(a,b) in enumerate(zip(target,rival))])*gamma
    derivative=rr*(dirs-y*(dirs*y).mean(-1,keepdim=True)*rr.square())
    attr=(derivative@layer.mlp.down_proj.weight.float())*aa[:n,-1].float()
    prototypes=t.stack([un[s].mean(0) for s in ix])*gamma
    static=((prototypes-prototypes.mean(0))@layer.mlp.down_proj.weight.float()).abs().mean(0)
    return attr.cpu().numpy(),static.cpu().numpy()


def norm(x):
    return x.float().norm(dim=-1)


def execute(m,rows,choices,new=None):
    t=m.t
    arms=BRANCHES if new else ['native']
    chunks=[setup(m,rows[i:i+BATCH]) for i in range(0,len(rows),BATCH)]
    scores=[];static=None;start=time.monotonic()
    for block in range(40):
        with m.block(block) as layer:
            for c in chunks:
                changes={}
                valid=c['valid'];mask=valid[:,None,None,:] & t.ones(WIDTH,WIDTH,dtype=t.bool,device='cuda').tril()
                position=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                current=arms if block>=26 else ['native']
                for arm in current:
                    x=c['x'].get(arm,c['x']['native']).cuda()
                    q,k,v=m.qkv(layer,x,m.rope(x,position))
                    z=m.attention(layer,q,k,v,mask).reshape_as(x)
                    if block==26 and arm in ('head','physical','rescue','rescue_ctrl'):
                        h=36;g=h//m.groups;sl=slice(h*128,(h+1)*128)
                        rep=t.nn.functional.scaled_dot_product_attention(q[:,h:h+1,-1:],k[:,g:g+1],v[:,g:g+1],attn_mask=(valid & ~c['span'])[:,None,None,:],dropout_p=0.)[:,0,0]
                        original=z[:,-1,sl].clone();z[:,-1,sl]=rep
                        if arm=='physical':z[:,-1,sl]=original
                    p=x+layer.self_attn.o_proj(z)
                    if block==26 and arm=='native':p_base=p[:,-1].clone()
                    if block==26 and arm=='head':changes['head']=p[:,-1].float()-p_base.float()
                    if block==26 and arm=='head_ctrl':
                        p[:,-1]=(p_base.float()+first.rotate(changes['head'])).to(p.dtype)
                        c['doses']['head']=t.stack((norm(changes['head']),norm(p[:,-1].float()-p_base.float())),-1).cpu().tolist()
                    h=layer.post_attention_layernorm(p)
                    ga=layer.mlp.gate_proj(h);up=layer.mlp.up_proj(h);a=layer.mlp.act_fn(ga)*up
                    if block in first.UNITS:
                        old=first.UNITS[block];which='b'+str(block)
                        if arm=='native':
                            a_base=a[:,-1,old].clone()
                            c['clean'][which]=t.stack([f[:len(c['qs']),-1,old] for f in (ga,up,a)],-1).float().cpu().numpy()
                        if arm=='physical':
                            original=a[:,-1,old].clone();a[:,-1,old]=0;a[:,-1,old]=original
                        if arm==which:a[:,-1,old]=0
                        if arm=='rescue':
                            # Use the very same matrix shape for unmodified and restored writes.
                            before=(p+layer.mlp.down_proj(a))[:,-1].float()
                            a[:,-1,old]=a_base
                        if block==39 and new and arm in ('learned8','static8'):
                            a[:,-1,new[arm]]=0
                    y=p+layer.mlp.down_proj(a)
                    if not new and block==39:
                        atr,static=rank_scores(m,layer,c,a,y,choices);scores.append(atr)
                    if arm=='native':y_base=y[:,-1].clone();native_state=y
                    if block in (36,39):
                        tags=['b'+str(block)]+(['learned8','static8'] if block==39 else [])
                        if arm in tags:changes[arm]=y[:,-1].float()-y_base.float()
                        if arm.endswith('_ctrl') and arm[:-5] in tags:
                            tag=arm[:-5];delta=changes[tag];ref=y[:,-1].float()
                            y[:,-1]=(ref+first.rotate(delta)).to(y.dtype)
                            c['doses'][tag]=t.stack((norm(delta),norm(y[:,-1].float()-ref)),-1).cpu().tolist()
                        if arm=='rescue':changes['rescue']=y[:,-1].float()-before
                        if arm=='rescue_ctrl':
                            delta=changes['rescue'];ref=y[:,-1].float()
                            y[:,-1]=(ref+first.rotate(delta)).to(y.dtype)
                            c['doses']['rescue'+str(block)]=t.stack((norm(delta),norm(y[:,-1].float()-ref)),-1).cpu().tolist()
                    if arm=='physical':c['equal'] &= bool(t.equal(native_state,y))
                    if 'next' not in c:c['next']={}
                    c['next'][arm]=y.cpu()
                c['x']=c.pop('next')
        if block==0 or (block+1)%5==0:progress('fixed-shape heldout' if new else 'training-only attribution',block+1,40,start,m)
    output=[];g36=[];g39=[]
    for c in chunks:
        statistics=[];top=[];original=None
        for arm in arms:
            logits=m.logits(c['x'][arm][:,-1].cuda())
            if arm=='native':original=logits.clone()
            if arm=='physical':c['equal'] &= bool(t.equal(original,logits))
            statistics.append(first.logits_info(logits,choices).cpu().numpy());top.append(logits.argmax(-1).tolist())
        for i,q in enumerate(c['qs']):
            scores_i=[s[i].tolist() for s in statistics];ids=[v[i] for v in top];target=COLORS.index(q['expected'])
            output.append(dict(case_id=q['case_id'],family_id=q['id'],input=q['prompt'],noun=q['noun'],split=q['split'],frame=q['frame'],expected=q['expected'],
                               output=m.tok.decode([ids[0]]),top=ids,correct=ids[0] in choices[target],scores=scores_i,restored=c['equal'] if new else None,
                               doses={k:v[i] for k,v in c['doses'].items()},counterexample=None if ids[0] in choices[target] else 'Unrestricted first token differs from human modal colour'))
        g36.append(c['clean']['b36']);g39.append(c['clean']['b39'])
    return output,np.vstack(scores) if scores else None,static,np.vstack(g36),np.vstack(g39)


def behavior(rows):
    gates={}
    for frame in (0,1):
        r=[x for x in rows if x['frame']==frame]
        gates[str(frame)]=dict(n=len(r),correct=sum(x['correct'] for x in r),passed=len(r)>=16 and len({x['expected'] for x in r})>=3 and sum(x['correct'] for x in r)>=len(r)*.5)
    return gates


def collect():
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=first.rows(qp);pp=first.read(qp.parent/'protocol.json')
    rid=first.read(qp.parent/'review.json')['server_run_id']
    assert rid and digest(pp)==first.read(qp.parent/'preflight.json')['plan_sha256'] and pp['analysis']['selection']['versions']==versions() and file_sha(qp)==pp['dataset']['content_sha256']
    choices=first.read(BASE/'plan.json')['analysis']['selection']['choices']
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='固定形状物体色干预')
    artifacts={'sources.zip':'script'}
    def manifest():
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in artifacts.items()]))
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for f in versions():z.write(ROOT/f,f)
    manifest();checked_model_snapshot()
    prod=first.rows(PARENT/'case_results.jsonl')
    cutoff={}
    for split in ('train','validation','test'):
        src=[r for r in prod if first.groups(r) and r['split']==split]
        cutoff[split]=all(sum(r['correct'] for r in src if r['frame']==f)>=.5*sum(r['frame']==f for r in src) for f in (0,1))
    assert first.read(PARENT/'server-receipt.json')['receipt_sha256']==pp['analysis']['selection']['old_receipt']
    assert file_sha(PARENT/'case_results.jsonl')==next(a['sha256'] for a in first.read(PARENT/'server-receipt.json')['artifacts'] if a['name']=='case_results.jsonl')
    full=[];report=dict(run_id=rid,phase='started',gates={},cells={});rng=np.random.default_rng(first.SEED)
    save(w/'conclusion.json',report)
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        model=Engine()
        try:
            train=[q for q in qs if q['split']=='train']
            data,rank,static,g36,g39=execute(model,train,choices)
            gates=behavior(data);report['gates']['train']=gates;full.extend(data)
            count=Counter(q['expected'] for q in train if q['frame']==0)
            means=np.mean([rank[[q['expected']==c for q in train]].mean(0) for c in COLORS if count[c]>=3],axis=0)
            pick=lambda v:np.argsort(-v,kind='stable')[:8].tolist()
            units=dict(learned8=pick(means),static8=pick(static))
            assert min(means[units['learned8']])>0
            save(w/'frozen-units.json',dict(units=units,train_objects=count,registered_plan=digest(pp)))
            np.savez_compressed(w/'training-attribution.npz',scores=rank,overall=means,static=static,ids=np.array([q['case_id'] for q in train]),gua36=g36,gua39=g39)
            artifacts.update({'training-attribution.npz':'native_field','frozen-units.json':'evidence'});manifest()
            report.update(units=units,arms=BRANCHES,frozen_units_sha=file_sha(w/'frozen-units.json'))
            for split in ('validation','test'):
                if not cutoff[split] or not all(v['passed'] for v in gates.values()):
                    report['gates'][split]={'passed':False,'reason':'parent behavior or training gate failed'}
                    continue
                selection=[q for q in qs if q['split']==split]
                r,_,_,s36,s39=execute(model,selection,choices,new=units)
                full+=r;sgates=behavior(r);report['gates'][split]=sgates
                np.savez_compressed(w/(split+'.npz'),ids=np.array([q['case_id'] for q in selection]),gua36=s36,gua39=s39)
                artifacts[split+'.npz']='native_field'
                for arm in STAGES+['rescue']:
                    for frame in (0,1):
                        es=[];base_flips=0;control_flips=0;rejected=Counter()
                        eligible=[t for t in r if t['frame']==frame]
                        for item in eligible:
                            ds=['rescue36','rescue39'] if arm=='rescue' else [arm]
                            if not item['restored']:rejected['restoration']+=1;continue
                            if any(d<.01 or not .9<=v/d<=1.1 for d,v in (item['doses'][d] for d in ds)):
                                rejected['dose']+=1;continue
                            j=BRANCHES.index(arm);k=BRANCHES.index(arm+'_ctrl')
                            target=COLORS.index(item['expected'])
                            def margin(s):return s[target]-max(x for idx,x in enumerate(s) if idx!=target)
                            effect=margin(item['scores'][k])-margin(item['scores'][j])
                            es.append(-effect if arm=='rescue' else effect)
                            base_flips+=item['top'][j]!=item['top'][0];control_flips+=item['top'][k]!=item['top'][0]
                        ci=interval(es,rng)
                        report['cells'][f'{split}-{frame}-{arm}']=dict(n=len(eligible),matched=len(es),stats=ci,invalid=rejected,flips=base_flips,control_flips=control_flips,
                            passed=bool(all(v['passed'] for v in sgates.values()) and ci and len(es)>=max(16,.8*len(eligible)) and ci['ci99'][0]>0))
                manifest()
            for r in full:r['run_id']=rid
            write_lines(w/'case_results.jsonl',full)
            report.update(phase='completed',cases=len(full),heldout_restored=sum(r['restored'] is True for r in full))
            save(w/'conclusion.json',report)
        finally:model.close()


if __name__=='__main__':
    {'freeze':freeze,'collect':collect}[sys.argv[1]]()
