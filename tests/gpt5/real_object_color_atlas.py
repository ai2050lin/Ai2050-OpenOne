"""Measure isolated real-object names and test the archived colour candidates on Qwen3-14B."""
from collections import Counter
from functools import partial
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0] = [str(ROOT/'tests/gpt5'), str(ROOT/'tests/glm5'), str(ROOT)]
from real_object_color_material import COLORS, FRAMES, OUT, write_lines
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan
from long_color_binding import MODEL, SNAPSHOT, checked_model_snapshot, progress

ENTRY = ROOT/'tests/gpt5/real_object_color_atlas.py'
UNITS = {36:[1526,11100,12899,12067,6672,15151,8584,6198],39:[8578,720,6346,16269]}
ARMS = ['native','head','head_control','b36','b36_control','b39','b39_control','head_restore_groups','head_restore_control','physical_restore']
SEED = 2026112606
RULES = dict(
    sources='All CoDa object IDs in published splits; Visual Genome exact basic colour, single synset, at least 25 separately identified images and a usable English name. Fixed 11 colours in author order. Raw photo instances and all sense rows retained. Images, instances, synsets, strings and questions stay separate.',
    behavior='Single-colour CoDa objects, excluding colour words in the noun. Before interventions, both wordings separately on published train and test each need >=16 objects, >=3 target colours, >=0.50 unrestricted next-token top-1 naming human modal colour. No per-item success selection. Multi/Any, validation and VG descriptive. No generated sentence or image classification.',
    causality='CoDa test Single nonlexical, all objects including wrong baseline. B26/H36 redistributes its final attention off the object span onto other visible tokens. B36/39 zero specified native A at final position; matched controls rotate the actual residual difference by 173 coordinates and alternate signs. E=control minus edit margin (human modal vs strongest rival). Eligible when residual norms >=0.01 and ratio in [0.90,1.10], exact native restoration of all logits. Both frames require >=80% eligible, at least 16 objects, positive means and strictly positive two-sided 99% bootstrap lower bounds; three candidate tests remain scoped to this naming task. Report all rows and actual free flips.',
    mediation='After head edit jointly restore both frozen activation groups from clean same-object run at their own layers, compare with sequentially rotated equal-dose rescue on head-edited background. Check both actual rescue doses, track baseline head effect and per-frame rescue; do not infer unique pathway or divide by tiny effects.',
    prediction='CoDa train only to fit mapping to same-frame centered model colour logits. Compare fixed regularised ridge from character trigrams, 12 original unit activations, both, and training mean; test on original held-out test nouns excluding exact train names. Report R2 relative to train mean and MSE. All data acquisition uses frozen candidates from archive task; no model training, threshold search or selection using test.',
    full='All eligible model questions retain unrestricted argmax, 11 grouped scores, human or image-derived distribution, native head weights on tokens, 128 head channels and all named MLP G/U/A. Match photographed class using common name, with no photograph in prompt. Report common-name overlap across collections.',
)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def versions():
    names = [ENTRY, ROOT/'tests/gpt5/real_object_color_material.py', ROOT/'tests/gpt5/real_object_color_scores.py',
             ROOT/'tests/glm5/kv_bf_q14.py',ROOT/'tests/glm5/long_color_binding.py',
             ROOT/'tests/glm5/run_routine_test.py', ROOT/'tests/glm5/source_binding_resources.py']
    return {p.relative_to(ROOT).as_posix():file_sha(p) for p in names}


def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT, 3*2**30, operation='冻结真实物品颜色图谱')
    inv = read(OUT/'external-inventory.json')
    for f,sha in inv['files'].items():
        if file_sha(OUT/f)!=sha:
            raise ValueError('Source differs: '+f)
    t = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    choices = []
    for c in COLORS:
        words = [c, 'grey'] if c=='gray' else [c]
        ids = {v[0] for word in words for text in (word, ' '+word, word.capitalize(), ' '+word.capitalize())
               if len(v:=t.encode(text,add_special_tokens=False))==1}
        if not ids:
            raise ValueError(c)
        choices.append(sorted(ids))
    assert sum(map(len,choices)) == len(set(sum(choices,[])))
    questions = []
    for obj in rows(OUT/'model-objects.jsonl'):
        noun = obj['noun']
        for frame,template in enumerate(FRAMES):
            prompt = template.format(noun=noun)
            start = len(template.split('{noun}')[0])
            enc = t(prompt,add_special_tokens=False,return_offsets_mapping=True)
            span = [i for i,(a,b) in enumerate(enc.offset_mapping) if a<start+len(noun) and b>start]
            assert span and span[-1] < len(enc.input_ids)-1
            questions.append(dict(**obj,case_id=f"{obj['source']}-{obj['id']}-{frame}",family_id=obj['id'],frame=frame,
                                  prompt=prompt,input_ids=enc.input_ids,span=span,expected=COLORS[int(np.argmax(obj['label']))],
                                  lexical=bool(set(re.findall(r'[a-z]+',noun))&set(COLORS+['grey']))))
    qp=OUT/'questions.jsonl'
    write_lines(qp,questions)
    qsha=file_sha(qp)
    code=versions()
    params=dict(RULES,colors=COLORS,choices=choices,units=UNITS,head=[26,36],versions=code,
                material=inv['files'],seed=SEED)
    plan=dict(schema='research_test_plan.v1',kind='real',title='真实物品典型色与照片色分布：Qwen3-14B 选源头及神经元迁移',
              objective='真实物体名称如何影响颜色预测，档案任务的原生候选在未见物体命名上是否具有可干预的贡献？',
              principle=RULES['sources'],hypothesis='冻结的颜色候选在跨物体的真实典型色命名上具有可预测、可干预的共享作用。',
              alternatives='物体名称本身足以预测；人工判断与照片条件不同；候选仅参与档案读取或仅压低某种竞争色。',
              domains=['KN'],family_ids=['real-object-color','typical-color-naming','color-source-transfer'],criteria=RULES['behavior']+' '+RULES['causality'],
              dataset=dict(id='coda-vg-grounded-color',revision='1',case_count=len(questions),content_sha256=qsha,questions_file_sha256=qsha,
                           split_manifest_sha256=digest([(q['source'],q['id'],q['split']) for q in questions]),exposure=RULES['sources']+' Public corpora; model pretraining exposure unknown.'),
              acquisition=dict(model_id='Qwen3-14B',model_snapshot=SNAPSHOT,tokenizer_sha256=file_sha(MODEL/'tokenizer.json'),seed=SEED,
                               inputs_sha256=digest([q['input_ids'] for q in questions]),questions_file_sha256=qsha,code_sha256=digest(code),entrypoint_sha256=file_sha(ENTRY),
                               precision='native BF16 CUDA; FP32 summary',environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],greedy_steps=1,chat_template=False,batch=32),
                               capture=dict(layers=[26,36,39],targets=['B26/H36']+[f'B{l}/U{i}' for l,un in UNITS.items() for i in un],
                                            readouts=['last prompt token','object token span'],boundary=RULES['full'])),
              analysis=dict(method_version='real-object-color-atlas.v1',selection=params,scoring_sha256=digest(params),code_sha256=digest(code),
                            required_artifact_roles=['native_field','questions','case_results','results']),
              entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'])
    validate_plan(plan)
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=json.loads(json.dumps(plan)):
        raise ValueError('Earlier freeze differs')
    save(OUT/'plan.json',plan)
    print('frozen',len(questions),digest(plan),flush=True)


def groups(q):
    return q['source']=='CoDa' and q['group']=='Single' and not q['lexical']


def logits_info(logits,choices):
    import torch
    return torch.stack([logits[:,ids].float().logsumexp(-1) for ids in choices],dim=-1)


def rotate(delta):
    out=delta.roll(173,dims=-1).clone()
    out[...,::2]*=-1
    return out


def run_forward(m, questions, choices, causal=False):
    import torch
    chunks = []
    variants = ARMS if causal else ['native']
    batch_size = 32 if not causal else 4
    for first in range(0,len(questions),batch_size):
        qs=questions[first:first+batch_size]
        width=max(len(q['input_ids']) for q in qs)
        ids=torch.full((len(qs),width),m.tok.pad_token_id,dtype=torch.long)
        spans=torch.zeros_like(ids,dtype=torch.bool)
        valid=torch.zeros_like(spans)
        for i,q in enumerate(qs):
            n=len(q['input_ids'])
            ids[i,-n:]=torch.tensor(q['input_ids'])
            valid[i,-n:]=True
            spans[i,[width-n+p for p in q['span']]]=True
        x=m.decoder.embed_tokens(ids.cuda()).detach().cpu()
        chunks.append(dict(qs=qs,valid=valid,spans=spans,x=x.repeat(len(variants),1,1),raw={},doses={}))
    tic=time.monotonic()
    # Keep one native layer resident while advancing all object batches through it.
    for block in range(len(m.layers)):
        with m.block(block) as layer:
            for chunk in chunks:
                x=chunk['x'].cuda()
                n=len(chunk['qs']); length=x.shape[1]; slots=len(variants)
                valid=chunk['valid'].cuda().repeat(slots,1)
                positions=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                angles=m.rope(x,positions)
                mask=valid[:,None,None,:] & torch.ones(length,length,device='cuda',dtype=torch.bool).tril()
                q,k,v=m.qkv(layer,x,angles)
                z=m.attention(layer,q,k,v,mask).reshape_as(x)
                stats=chunk['raw']
                o=layer.self_attn.o_proj(z)
                post=x+o
                if block==26:
                    h=36; g=h//m.groups
                    qs=q[:n,h,-1:].float()
                    ks=k[:n,g].float()
                    scores=(qs @ ks.transpose(-1,-2))*128**-.5
                    probs=scores.masked_fill(~valid[:n,None],-torch.inf).softmax(-1)[:,0]
                    stats['attention']=probs.cpu().numpy()
                    stats['head128']=z[:n,-1,h*128:(h+1)*128].float().cpu().numpy()
                    if causal:
                        off=valid[:n] & ~chunk['spans'].cuda()
                        replacement=torch.nn.functional.scaled_dot_product_attention(q[:n,h:h+1,-1:],k[:n,g:g+1],v[:n,g:g+1],attn_mask=off[:,None,None,:],dropout_p=0.)[:,0,0]
                        edited=z[:n].clone()
                        edited[:,-1,h*128:(h+1)*128]=replacement
                        alt=x[:n,-1]+layer.self_attn.o_proj(edited)[:,-1]
                        delta=alt.float()-post[:n,-1].float()
                        control=(post[:n,-1].float()+rotate(delta)).to(x.dtype)
                        chunk['doses']['head']=norm_pair(post[:n,-1],alt,control)
                        for arm in ('head','head_restore_groups','head_restore_control'):
                            j=variants.index(arm);post[j*n:(j+1)*n,-1]=alt
                        j=variants.index('head_control');post[j*n:(j+1)*n,-1]=control
                pre=layer.post_attention_layernorm(post)
                gate=layer.mlp.gate_proj(pre)
                up=layer.mlp.up_proj(pre)
                a=layer.mlp.act_fn(gate)*up
                if block in UNITS:
                    unit=UNITS[block]
                    stats[f'gua{block}']=torch.stack([f[:n,-1,unit] for f in (gate,up,a)],-1).float().cpu().numpy()
                y=post+layer.mlp.down_proj(a)
                if causal and block in UNITS:
                    tag=f'b{block}'
                    for base,branch,control in [('native',tag,tag+'_control'),('head_restore_groups','head_restore_groups','head_restore_control')]:
                        j=variants.index(branch); sl=slice(j*n,(j+1)*n)
                        source=a[sl].clone()
                        source[:,-1,unit] = 0 if base=='native' else a[:n,-1,unit]
                        alternative=post[sl,-1]+layer.mlp.down_proj(source)[:,-1]
                        delta=alternative.float()-y[sl,-1].float()
                        ci=variants.index(control);cs=slice(ci*n,(ci+1)*n)
                        ref=y[cs,-1].clone()
                        ctl=(ref.float()+rotate(delta)).to(y.dtype)
                        key=tag if base=='native' else 'rescue'+str(block)
                        chunk['doses'][key]=torch.stack((delta.norm(dim=-1),(ctl.float()-ref.float()).norm(dim=-1)),-1).cpu().numpy()
                        y[sl,-1]=alternative
                        y[cs,-1]=ctl
                    # Restore the deliberately zeroed coordinates before the real output projection.
                    j=variants.index('physical_restore');sl=slice(n*j,n*(j+1))
                    back=a[sl].clone();back[:,-1,unit]=0;back[:,-1,unit]=a[:n,-1,unit]
                    y[sl]=post[sl]+layer.mlp.down_proj(back)
                chunk['x']=y.cpu()
        if block==0 or (block+1)%5==0:
            progress('causal' if causal else 'natural',block+1,len(m.layers),tic,m)
    out=[]
    for chunk in chunks:
        n=len(chunk['qs'])
        logits=m.logits(chunk.pop('x')[:,-1].cuda())
        scores=logits_info(logits,choices).reshape(len(variants),n,-1).cpu().numpy()
        top=logits.argmax(-1).reshape(len(variants),n).tolist()
        if causal:
            match=(logits[:n]==logits[-n:]).all(-1).tolist()
        for i,q in enumerate(chunk['qs']):
            item=dict(case_id=q['case_id'],scores=scores[:,i].tolist(),top=[x[i] for x in top],
                      head128=chunk['raw']['head128'][i],attention=chunk['raw']['attention'][i,-len(q['input_ids']):],
                      gua36=chunk['raw']['gua36'][i],gua39=chunk['raw']['gua39'][i])
            if causal:
                item.update(restored=match[i],doses={k:v[i].tolist() for k,v in chunk['doses'].items()})
            out.append(item)
    return out


def norm_pair(base,alt,ctl):
    import torch
    return torch.stack([(x.float()-base.float()).norm(dim=-1) for x in (alt,ctl)],-1).cpu().numpy()


def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from real_object_color_scores import summarize
    path=Path(os.environ['AI2050_TEST_QUESTIONS'])
    plan=read(path.parent/'protocol.json')
    rid=read(path.parent/'review.json')['server_run_id']
    assert rid and digest(plan)==read(path.parent/'preflight.json')['plan_sha256']
    p=plan['analysis']['selection']
    assert p['versions']==versions() and file_sha(path)==plan['dataset']['content_sha256']
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='物体颜色原生场与因果读出')
    qs=rows(path);choices=p['choices'];results=[];arts={}
    def manifest():
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in arts.items()]))
    with ZipFile(w/'sources.zip','w',compression=ZIP_DEFLATED) as z:
        for f in versions():z.write(ROOT/f,f)
    arts['sources.zip']='script'
    for f in ['external-inventory.json','photo-instances.tsv.gz','photo-classes.jsonl']:
        if f in p['material'] and file_sha(OUT/f)!=p['material'][f]:raise ValueError(f)
        shutil.copyfile(OUT/f,w/f);arts[f]='evidence'
    manifest()
    save(w/'conclusion.json',dict(state='started',run=rid))
    checked_model_snapshot()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        model=Engine()
        try:
            observations=run_forward(model,qs,choices)
            head=[];g36=[];g39=[]
            for q,r in zip(qs,observations,strict=True):
                head.append(r.pop('head128'));g36.append(r.pop('gua36'));g39.append(r.pop('gua39'))
                att=r.pop('attention')
                target=COLORS.index(q['expected'])
                results.append(dict(case_id=q['case_id'],run_id=rid,family_id=q['id'],source=q['source'],split=q['split'],group=q['group'],
                                    noun=q['noun'],frame=q['frame'],lexical=q['lexical'],input=q['prompt'],label=q['label'],target=target,
                                    scores=r['scores'][0],top=r['top'][0],output=model.tok.decode(r['top']),correct=r['top'][0] in choices[target],
                                    attention=att.tolist(),object_mass=float(att[q['span']].sum()),native_row=len(head)-1,
                                    causal=None,missing='Outside frozen intervention scope or gate pending'))
            np.savez_compressed(w/'native.npz',case_ids=np.array([q['case_id'] for q in qs]),head128=np.stack(head),gua36=np.stack(g36),gua39=np.stack(g39))
            arts['native.npz']='native_field';manifest()
            write_lines(w/'case_results.jsonl',results)
            gates={}
            for split in ('train','test'):
                for frame in (0,1):
                    selection=[r for r in results if groups(r) and r['split']==split and r['frame']==frame]
                    correct=sum(r['correct'] for r in selection)
                    gates[f'{split}-{frame}']=dict(n=len(selection),correct=correct,passed=len(selection)>=16 and len({r['target'] for r in selection})>=3 and correct>=len(selection)*.50)
            print('behavior gates',gates,flush=True)
            if all(g['passed'] for g in gates.values()):
                where=[i for i,q in enumerate(qs) if groups(q) and q['split']=='test']
                for i,e in zip(where,run_forward(model,[qs[i] for i in where],choices,True),strict=True):
                    row=results[i]
                    row['causal']={key:e[key] for key in ['scores','top','doses','restored']}
                    row['causal']['batch_recheck_max_logit_difference']=float(np.max(np.abs(np.array(row['scores'])-e['scores'][0])))
                    row['missing']=None
            else:
                for q,r in zip(qs,results):
                    if groups(q) and q['split']=='test':r['missing']='Fresh true-object naming did not clear all frozen behavior gates'
            write_lines(w/'case_results.jsonl',results)
            summary=summarize(results,np.stack(g36),np.stack(g39),ARMS,choices,SEED)
            save(w/'conclusion.json',dict(run=rid,state='completed',behavior_gates=gates,external=read(OUT/'external-inventory.json'),**summary))
        finally:
            model.close()


if __name__=='__main__':
    {'freeze':freeze,'collect':collect}[sys.argv[1]]()
