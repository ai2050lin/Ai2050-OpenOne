"""Transfer colour-conditioned, training-derived attention and MLP candidates to independent photo names."""
from collections import Counter
from functools import partial
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').exists())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import real_object_color_atlas as base
import real_object_color_native as N
from real_object_color_material import COLORS,write_lines
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import save,runtime_identity
from shared.dist_protocol.test_archive import file_sha,digest,validate_plan
from long_color_binding import progress,checked_model_snapshot

ENTRY=ROOT/'tests/gpt5/real_object_color_paths.py'
OUT=base.OUT/'conditional-paths'
RECOVER=ROOT/'tests/gpt5/result/routine-work/run-a14e8pwn'
ARMS=['native','physical','head','head_ctrl','unit','unit_ctrl','decoy','rescue','rescue_ctrl']
RULES=dict(material='Training only CoDa Single non-colour-named, both prompts. For transfer take unique English noun among VG candidate senses, absent from every CoDa noun, no basic colour word. Require >=25 photos, >=60% image-derived modal colour, >=12 distinct eligible senses/colour and >=3 CoDa training examples. Meanings, not individual photos, are the unit. Original natural outputs existed before freeze; no prior native interventions on these VG names.',
           discovery='Freeze 32 B39 coordinates for each colour by mean signed gradient×activation on CoDa train, each noun two wordings. For every B0..38 and query head compute its object-span attention-weighted value, native O projection and fixed difference of that colour versus mean colour output direction including RMS gain. For colour c rank by mean span-write in c objects minus mean on all other objects, along SAME c direction. Freeze one maximum per colour. Never inspect transfer responses or adjust candidates before candidate file is written.',
           gate='Each photo colour separately, both prompts must individually yield its photo modal colour as unrestricted first token in >=50% of eligible names and contain >=12. Rejected cells retain all prompts with missing reason. No per-object correct-only selection. Human and image annotations, other colour labels and full distributions are retained in the parent.',
           causal='At fixed [12,64] answer token compare source head redistributing object-span attention, selected B39 32-unit suppression, decoy next eligible colour group suppression rescaled to same actual residual norm, and clean B39 32-unit rescue on the head-edited state. Compare each with signed-rotation at same point and dose; in both views preserve physical head and all native 32 after edit-and-restore and all 40 layers and whole output logits. For each colour, each wording separately, >=80% plus >=12 valid objects (>=.01 and dose ratio .90..1.10). Require 99.9% two-sided object-bootstrap lower bound >0 for each named effect under both wordings, incl own vs decoy for colour-specific claim. A mediated-path claim additionally requires positive head, positive MLP and positive rescue under both frames. Test learned candidates only within predeclared gates. Replicates are object senses not repeated prompts; report flips and failures.')


def code():
    return N.versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}


def freeze():
    checked_dir(OUT,2*2**30,operation='冻结跨来源物类与颜色特异路径')
    old=base.read(base.OUT/'plan.json')
    allq=base.rows(base.OUT/'questions.jsonl')
    tr=[q for q in allq if base.groups(q) and q['split']=='train']
    n_train=Counter(q['expected'] for q in tr if not q['frame'])
    names={q['noun'] for q in allq if q['source']=='CoDa'}
    counts=Counter(q['noun'] for q in allq if q['source']=='VG' and not q['frame'])
    test=[q for q in allq if q['source']=='VG' and not q['lexical'] and counts[q['noun']]==1 and q['noun'] not in names and max(q['label'])>=.60]
    n_test=Counter(q['expected'] for q in test if not q['frame'])
    colors=[c for c in COLORS if n_test[c]>=12 and n_train[c]>=3]
    qq=tr+[q for q in test if q['expected'] in colors]
    assert all(len(q['input_ids'])<=N.WIDTH for q in qq)
    qp=OUT/'questions.jsonl';write_lines(qp,qq);qsha=file_sha(qp);vers=code()
    opts=RULES|dict(versions=vers,colors=colors,discovery_sha=file_sha(RECOVER/'training-attribution.npz'),
                    parent=base.read(RECOVER/'server-receipt.json')['receipt_sha256'],shape=[N.BATCH,N.WIDTH],choices=old['analysis']['selection']['choices'])
    p=old|dict(title='跨物类颜色通路：人类判断中发现的源头和 B39 分颜色单元迁移到照片类别',
         objective='能否预测一个真实物体类别的颜色，并在新类别上确认分颜色的注意力来源、MLP 写入和串联恢复？',
         principle=RULES['discovery'],hypothesis='按颜色冻结的单元组在新类别中比等幅旋转和其他颜色组更能削弱本色优势。',alternatives='共享色词输出方向、源头不准、对象命名多义、无稳定中介。',criteria=RULES['gate']+' '+RULES['causal'],
         dataset=old['dataset']|dict(id='coda-train-to-photo-heldout',case_count=len(qq),questions_file_sha256=qsha,content_sha256=qsha,
             split_manifest_sha256=digest([(q['source'],q['id'],q['frame']) for q in qq]),exposure=RULES['material']),
         acquisition=old['acquisition']|dict(questions_file_sha256=qsha,code_sha256=digest(vers),entrypoint_sha256=file_sha(ENTRY),
             environment_sha256=digest(runtime_identity()),inputs_sha256=digest([q['input_ids'] for q in qq]),generation=dict(batch=N.BATCH,width=N.WIDTH,greedy_steps=1,script_args=['collect']),
             capture=dict(layers=list(range(40)),targets=[],readouts=['final token','object span'],boundary='All heads B0–B38 discovery colour-direction span writes; test selected head128+attention, B39 32 G/U/A, scores, physical recovery and matched interventions. Indices in frozen candidate file.')),
         analysis=dict(method_version='real-object-color-conditioned-paths.v1',selection=opts,code_sha256=digest(vers),scoring_sha256=digest(opts),required_artifact_roles=['native_field','questions','case_results','results']),
         entrypoint_sha256=file_sha(ENTRY))
    validate_plan(p);save(OUT/'plan.json',p);print(len(qq),colors,digest(p),flush=True)


def discovery(m,qs,choices):
    t=m.t
    prototypes=t.stack([m.model.lm_head.weight[ids].float().mean(0) for ids in choices])
    directions=(prototypes-prototypes.mean(0))*m.decoder.norm.weight.float()
    values=np.empty((len(qs),39,m.heads,len(COLORS)),dtype=np.float32)
    chunks=[N.setup(m,qs[i:i+N.BATCH]) for i in range(0,len(qs),N.BATCH)];start=time.monotonic()
    for b in range(39):
        with m.block(b) as l:
            weight=(directions@l.self_attn.o_proj.weight.float()).reshape(len(COLORS),m.heads,128)
            for j,c in enumerate(chunks):
                x=c['x']['native'].cuda();valid=c['valid'];pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                q,k,v=m.qkv(l,x,m.rope(x,pos));kk=k.repeat_interleave(m.groups,dim=1)
                logits=(q[:,:,-1:].float()*kk.float()).sum(-1)*128**-.5
                att=logits.masked_fill(~valid[:,None],-t.inf).softmax(-1)*c['span'][:,None]
                val=t.einsum('bhs,bhsd->bhd',att,v.float().repeat_interleave(m.groups,dim=1))
                n=len(c['qs']);values[j*N.BATCH:j*N.BATCH+n,b]=t.einsum('bhd,chd->bhc',val,weight)[:n].cpu().numpy()
                mask=valid[:,None,None,:]&t.ones(N.WIDTH,N.WIDTH,dtype=t.bool,device='cuda').tril()
                c['x']['native']=m.residual(l,x,m.attention(l,q,k,v,mask)).cpu()
        if not b or (b+1)%5==0:progress('all native head candidates',b+1,39,start,m)
    return values


def transfer(m,questions,candidates,choices):
    t=m.t
    chunks=[];start=time.monotonic()
    for col in candidates:
        q=[v for v in questions if v['expected']==col]
        for i in range(0,len(q),N.BATCH):
            c=N.setup(m,q[i:i+N.BATCH]);c['color']=col;c['raw']={};chunks.append(c)
    if not chunks:return [],{}
    for b in range(40):
        with m.block(b) as l:
            for c in chunks:
                col=c['color'];addr=candidates[col];src,head=addr['head'];units=addr['units'];decoy=addr['decoy_units'];valid=c['valid']
                mask=valid[:,None,None,:]&t.ones(N.WIDTH,N.WIDTH,dtype=t.bool,device='cuda').tril()
                pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                changes={};new={}
                for arm in ARMS if b>=src else ['native']:
                    x=c['x'].get(arm,c['x']['native']).cuda()
                    q,k,v=m.qkv(l,x,m.rope(x,pos));z=m.attention(l,q,k,v,mask).reshape_as(x)
                    if b==src:
                        sl=slice(head*128,(head+1)*128);g=head//m.groups
                        if arm=='native':
                            logits=(q[:,head,-1:].float()*k[:,g].float()).sum(-1)*128**-.5
                            c['raw']['attention']=logits.masked_fill(~valid,-t.inf).softmax(-1).cpu().numpy()
                            c['raw']['head128']=z[:,-1,sl].float().cpu().numpy()
                        if arm in ('head','physical','rescue','rescue_ctrl'):
                            original=z[:,-1,sl].clone()
                            z[:,-1,sl]=t.nn.functional.scaled_dot_product_attention(q[:,head:head+1,-1:],k[:,g:g+1],v[:,g:g+1],attn_mask=(valid&~c['span'])[:,None,None,:],dropout_p=0.)[:,0,0]
                            if arm=='physical':z[:,-1,sl]=original
                    p=x+l.self_attn.o_proj(z)
                    if b==src and arm=='native':pb=p[:,-1].float()
                    if b==src and arm=='head':changes['head']=p[:,-1].float()-pb
                    if b==src and arm=='head_ctrl':
                        d=changes['head'];p[:,-1]=(pb+base.rotate(d)).to(x.dtype)
                        c['doses']['head']=t.stack((N.norm(d),N.norm(p[:,-1].float()-pb)),-1).cpu().tolist()
                    h=l.post_attention_layernorm(p);gate=l.mlp.gate_proj(h);up=l.mlp.up_proj(h);a=l.mlp.act_fn(gate)*up
                    if b==39:
                        if arm=='native':
                            ab=a[:,-1,units].clone();c['raw']['gua']=t.stack([v[:,-1,units] for v in (gate,up,a)],-1).float().cpu().numpy()
                        if arm=='unit':a[:,-1,units]=0
                        if arm=='physical':
                            saved=a[:,-1,units].clone();a[:,-1,units]=0;a[:,-1,units]=saved
                        if arm=='rescue':
                            before=(p+l.mlp.down_proj(a))[:,-1].float();a[:,-1,units]=ab
                        if arm=='decoy':a[:,-1,decoy]=0
                    y=p+l.mlp.down_proj(a)
                    if arm=='native':native=y;yb=y[:,-1].float()
                    if arm=='physical':c['equal'] &= bool(t.equal(native,y))
                    if b==39:
                        if arm=='unit':changes['unit']=y[:,-1].float()-yb
                        if arm=='rescue':changes['rescue']=y[:,-1].float()-before
                        if arm in ('unit_ctrl','rescue_ctrl','decoy'):
                            key=arm.replace('_ctrl','');ref=y[:,-1].float()
                            if key=='decoy':
                                d=changes['unit'];v=ref-yb
                                shift=v*(N.norm(d)/N.norm(v).clamp_min(1e-12))[:,None];ref=yb
                            else:
                                d=changes[key];shift=base.rotate(d)
                            y[:,-1]=(ref+shift).to(y.dtype)
                            c['doses'][key]=t.stack((N.norm(d),N.norm(y[:,-1].float()-ref)),-1).cpu().tolist()
                    new[arm]=y.cpu()
                c['x']=new
        if not b or (b+1)%5==0:progress('independent photo concepts',b+1,40,start,m)
    records=[];raw={k:[] for k in ('head128','attention','gua')}
    for c in chunks:
        sc=[];tops=[]
        for arm in ARMS:
            v=m.logits(c['x'][arm][:,-1].cuda())
            if arm=='native':orig=v.clone()
            if arm=='physical':c['equal'] &= bool(t.equal(orig,v))
            sc.append(base.logits_info(v,choices).cpu().numpy());tops.append(v.argmax(-1).tolist())
        for i,q in enumerate(c['qs']):
            records.append(dict(case_id=q['case_id'],family_id=q['id'],noun=q['noun'],frame=q['frame'],input=q['prompt'],expected=q['expected'],
                                scores=[s[i].tolist() for s in sc],top=[s[i] for s in tops],output=m.tok.decode([tops[0][i]]),restored=c['equal'],native_row=len(records),
                                doses={k:v[i] for k,v in c['doses'].items()}))
            for k in raw:raw[k].append(c['raw'][k][i])
    return records,{k:np.stack(v) for k,v in raw.items()}


def collect():
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=base.rows(qp);p=base.read(qp.parent/'protocol.json');s=p['analysis']['selection']
    rid=base.read(qp.parent/'review.json')['server_run_id'];assert rid and base.read(qp.parent/'preflight.json')['plan_sha256']==digest(p) and code()==s['versions'] and file_sha(qp)==p['dataset']['content_sha256']
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='物类与颜色特异通路')
    train=[q for q in qs if q['source']=='CoDa'];test=[q for q in qs if q['source']=='VG'];choices=s['choices'];colors=s['colors']
    addr={};arts={'sources.zip':'script'}
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for f in code():z.write(ROOT/f,f)
    def manifest():save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in arts.items()]))
    manifest();checked_model_snapshot();assert file_sha(RECOVER/'training-attribution.npz')==s['discovery_sha']
    rng=np.random.default_rng(base.SEED)
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        m=Engine()
        try:
            heads=discovery(m,train,choices)
            with np.load(RECOVER/'training-attribution.npz') as data:
                assert data['ids'].tolist()==[q['case_id'] for q in train]
                attr=data['scores']
            for c in colors:
                sel=np.array([q['expected']==c for q in train]);idx=COLORS.index(c)
                contrast=heads[sel,:,:,idx].mean(0)-heads[~sel,:,:,idx].mean(0)
                addr[c]=dict(head=list(map(int,np.unravel_index(contrast.argmax(),contrast.shape))),units=np.argsort(-attr[sel].mean(0),kind='stable')[:32].tolist())
            for j,c in enumerate(colors):
                other=colors[(j+1)%len(colors)];addr[c].update(decoy=other,decoy_units=addr[other]['units'])
            save(w/'frozen-candidates.json',addr)
            np.savez_compressed(w/'training-head-writes.npz',ids=np.array([q['case_id'] for q in train]),span_writes=heads)
            arts.update({'training-head-writes.npz':'native_field','frozen-candidates.json':'evidence'});manifest()
            proof=base.read(N.PARENT/'server-receipt.json')
            assert file_sha(N.PARENT/'case_results.jsonl')==next(a['sha256'] for a in proof['artifacts'] if a['name']=='case_results.jsonl')
            old={r['case_id']:r for r in base.rows(N.PARENT/'case_results.jsonl')};gates={}
            for color in colors:
                cells=[]
                for f in (0,1):
                    group=[old[q['case_id']] for q in test if q['expected']==color and q['frame']==f]
                    cells.append(dict(n=len(group),correct=sum(r['correct'] for r in group)))
                gates[color]=dict(cells=cells,passed=all(v['n']>=12 and v['correct']>=.5*v['n'] for v in cells))
            active={c:v for c,v in addr.items() if gates[c]['passed']}
            actual,raw=transfer(m,test,active,choices);summary={}
            if actual:
                np.savez_compressed(w/'heldout-native.npz',ids=[r['case_id'] for r in actual],**raw);arts['heldout-native.npz']='native_field'
            for color in active:
                for f in (0,1):
                    group=[r for r in actual if r['expected']==color and r['frame']==f]
                    for arm,ctl in [('head','head_ctrl'),('unit','unit_ctrl'),('unit','decoy'),('rescue','rescue_ctrl')]:
                        e=[];flips=[0,0]
                        for r in group:
                            keys=['unit','decoy'] if ctl=='decoy' else [arm]
                            if not r['restored'] or any(a<.01 or not .9<=b/a<=1.1 for a,b in (r['doses'][k] for k in keys)):continue
                            def margin(k):
                                z=r['scores'][ARMS.index(k)];i=COLORS.index(color)
                                return z[i]-max(v for j,v in enumerate(z) if j!=i)
                            e.append((margin(ctl)-margin(arm))*(-1 if arm=='rescue' else 1))
                            for j,k in enumerate([arm,ctl]):flips[j]+=r['top'][ARMS.index(k)]!=r['top'][0]
                        ci=None
                        if e:
                            vals=np.array(e);means=vals[rng.integers(len(e),size=(80000,len(e)))].mean(-1);ci=np.quantile(means,[.0005,.9995]).tolist()
                        fixed_hits=sum(r['top'][0] in choices[COLORS.index(color)] for r in group)
                        summary[f'{color}-{f}-{arm}-{ctl}']=dict(n=len(group),matched=len(e),fixed_shape_naming_hits=fixed_hits,mean=float(np.mean(e)) if e else None,
                            ci999=ci,flips=flips,passed=bool(ci and ci[0]>0 and len(e)>=max(12,.8*len(group)) and fixed_hits>=.5*len(group)))
            done={r['case_id']:r for r in actual}
            for q in qs:
                ridq=q['case_id']
                if ridq not in done:
                    r=old[ridq];done[ridq]=dict(case_id=ridq,family_id=q['id'],input=q['prompt'],noun=q['noun'],frame=q['frame'],expected=q['expected'],
                        scores=[r['scores']],top=[r['top']],output=r['output'],missing='Training discovery only' if q['source']=='CoDa' else 'Colour failed frozen natural naming gate')
                r=done[ridq];r['run_id']=rid;r['counterexample']=None if r['top'][0] in choices[COLORS.index(q['expected'])] else 'Free first token differs from external mode'
            write_lines(w/'case_results.jsonl',[done[q['case_id']] for q in qs]);manifest()
            save(w/'conclusion.json',dict(run_id=rid,state='completed',candidate_sha=file_sha(w/'frozen-candidates.json'),gates=gates,cells=summary,arms=ARMS,
                candidates=addr,test_cases=len(test),interventions=len(actual),restored=sum(r['restored'] for r in actual)))
        finally:m.close()


if __name__=='__main__':
    {'freeze':freeze,'collect':collect}[sys.argv[1]]()
