"""Prospective green-anchored donor test of B39/U16269 with a blue-absent control."""
import json
import os
from functools import partial
from itertools import batched
from pathlib import Path
import random
import subprocess
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').exists())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import b39_single_transfer as prior
import b39_cross_roles as roles
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import save, runtime_identity
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan

ENTRY=ROOT/'tests/gpt5/b39_green_anchor.py'
OUT=ENTRY.parent/'result/b39_green_anchor_v1'
SRC=prior.SOURCE
FRAMES=('station','form')
PALETTES=('蓝绿','黄绿')
COLORS='红蓝绿黄'
SEED=313201
RULES=dict(frames=FRAMES,palettes=PALETTES,units=prior.UNITS,primary=16269,
    sample='32 previously unused coded exhibition parcels x 2 new prompts x blue-green/yellow-green x 2 color assignments. Same family in all 8 conditions. Match query-object identity, order, length, all tokens outside the changed slot(s). No blue/red mentions in yellow-green, no yellow/red in blue-green. All 8 candidate color word token IDs fixed. Closely related archival task.',
    behavior='Every frame x palette must clear original 75% paired margin, sign, first token in each early/length stratum of 8 families. At least 6/8 EOS-terminated exact free answers per target/stratum within 6 greedy tokens. Failure stops all edits. Natural fields retained.',
    natural='Freeze previous confirm-only target, rival and additive mean forecasts before new forward. On new families in both frames: with green rival, blue minus yellow H>0.5 and U>0.5; with green target, blue rival minus yellow rival H equivalent +/-0.5, and U>0.5. Criteria per contrast: 24/32 families in region and 95% simultaneous family-bootstrap mean intervals within region, Bonferroni 8. Also report per-family MSE of frozen grand/target/rival/additive outputs; no refit.',
    interventions='Within a palette, same family and wording, donor swaps the two color assignments. Last prompt token B39 unit 16269 only. G, U and GU copy natural donor effective gate, value, or both. Original BF16 at real GEMM shape, baseline/restore entire vocab and residual exact. Negative control signed rotation of realized residual at same location; require edit norm >=.01 and control/edit norm in [.90,1.10]. Exclude mismatched pairs, list all. Same-dose within each arm does not ensure same dose between palettes.',
    lexical='Primary effect E_b = logsumexp(two blue raw logits after edit) minus same after rotation. Predeclare arm U when host is first palette color (blue or yellow), G when host is green. Blue-green predicts E_b>0.50. In blue-absent yellow-green test absolute E_b<=0.50 for natural alternate donor; possible output bias despite no blue. Four per-frame/palette/host cells per frame, 24/32 families meeting threshold, at least 24 eligible; simultaneous equal-tail bootstrap CI for mean over eligible families (Bonferroni 8) entirely above .50 or inside [-.50,.50]. Coverage/individual success uses original 32. Record native and rotation doses and net per-arm, all four colors, aliases, logP, top1 and natural hits. Retain all cases and controls. Do not claim cross-palette dose-normalized specificity.',
    boundary='At least 24 natural clean-correct boundary families with competitor strongest outside accepted aliases and margin (0,1] for a natural-choice claim in that cell. Otherwise report counts only. Intervention effect on raw scores does not establish natural necessity.',
    uncertainty='80000 family-clustered bootstrap draws seed 313201, equal-tail .025/8 in two designated families of comparisons. Retain state/outcome counterexamples including absent effects or opposite signs. 32 independent families repeated across 8 conditions.')

def versions():
    return prior.versions()|{p.relative_to(ROOT).as_posix():file_sha(p) for p in (ENTRY,roles.ENTRY)}

def material(tok):
    ids={c:[tok.encode(w,add_special_tokens=False) for w in (c,c+'色')] for c in COLORS}
    if any(len(v)!=1 for pair in ids.values() for v in pair):
        raise ValueError('Not single-token answer')
    words={c:[v[0] for v in pair] for c,pair in ids.items()}
    assert len({x for pair in words.values() for x in pair})==8
    out=[]
    for i in range(32):
        family=f'crate-seal-{964800+i}'
        labels=[f'{k}/{964800+i}' for k in ('MJ','ZA','WF','YL')]
        target=i%2; early=i//2%2==0
        length=('standard','extended')[i//4%2]
        limit=480 if length=='standard' else 665
        notes=random.Random(SEED+i).sample(prior.old.NOTES,len(prior.old.NOTES))
        setting=['布景组','演练厅','陈列区','装订室','复核站','样品柜','转运台','测绘室'][(i//8+i%8)%8]
        for frame in FRAMES:
            group=[]
            for palette in PALETTES:
                pair=[]
                for arm,assigned in enumerate((palette,palette[::-1])):
                    rec=[f'货箱 {lab} 的封条颜色记作「{c}」。' for lab,c in zip(labels,assigned+'黑白',strict=True)]
                    ask=(f'核验员正在检查货箱 {labels[target]}。这只箱子的封条是什么颜色？仅答色名。' if frame=='station'
                         else f'根据上面的清点记录，为 {labels[target]} 填写封条颜色。只填该项。')
                    k=4 if early else 9
                    core=[setting+'货箱清点记录。',*notes[:k],rec[3],rec[0],notes[k],rec[1],rec[2]]
                    for end in range(k+9,len(notes)+1):
                        text='\n'.join([*core,*notes[k+1:end],ask])
                        prompt=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                        enc=tok(prompt,add_special_tokens=False,return_offsets_mapping=True)
                        if len(enc['input_ids'])>=limit: break
                    tokens=enc['input_ids']; offsets=enc['offset_mapping']
                    if not limit<=len(tokens)<=SRC.PAD-6 or any(c in text for c in COLORS if c not in palette):
                        raise ValueError('length or absent color control failed')
                    slots=[next(j for j,(a,b) in enumerate(offsets) if a<=prompt.index(rec[n])+rec[n].index(c)<b) for n,c in enumerate(assigned)]
                    reg=prior.old.spans(offsets,prompt,dict(record0=rec[0],record1=rec[1]))
                    pair.append(dict(case_id=f'{family}-{frame}-{palette}-{arm}',family_id=family,frame=frame,split=frame,arm=arm,
                        target=target,early=early,length=length,expected=assigned[target],assigned=list(assigned),labels=labels,
                        input=text,prompt=prompt,palette=palette,choices={c:words[c] for c in palette},all_choices=words,
                        token=dict(ids=tokens,slots=slots,read=len(tokens)-1,regions=reg)))
                prior.old.validate_pair(pair); group.extend(pair)
            for a,b in zip(group[:2],group[2:],strict=True):
                changed=[j for j,(x,y) in enumerate(zip(a['token']['ids'],b['token']['ids'],strict=True)) if x!=y]
                if changed!=[a['token']['slots'][a['assigned'].index('蓝')]]:
                    raise ValueError('Cross-palette one-slot control failed')
            out.extend(group)
    return out

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,4*2**30,operation='固定绿色的前瞻材料')
    close=roles.read(roles.OUT/'closeout.json')
    if not all((OUT/('query-'+k+'.json')).exists() for k in ('unit','green','method','parents')):
        raise ValueError('Missing official search')
    if close['run'] not in {r['id'] for r in roles.read(OUT/'query-parents.json')['items']}:
        raise ValueError('Prior result not found')
    source=Path(close['path']); receipt=roles.read(source/'server-receipt.json')
    if receipt['receipt_sha256']!=close['receipt'] or not receipt['readback_verified'] or file_sha(source/'conclusion.json')!=next(a['sha256'] for a in receipt['artifacts'] if a['name']=='conclusion.json'):
        raise ValueError('Previous coefficients not verified')
    models=roles.read(source/'conclusion.json')['predictions']
    qs=material(AutoTokenizer.from_pretrained(SRC.prior.MODEL,local_files_only=True))
    old=[q for p in [roles.SOURCE,prior.OUT,prior.old.OUT] for q in roles.lines(p/'questions.jsonl')]
    if {q['prompt'] for q in qs}&{q['prompt'] for q in old} or {q['family_id'] for q in qs}&{q['family_id'] for q in old} or len({q['prompt'] for q in qs})!=256:
        raise ValueError('Repeated materials')
    qpath=OUT/'questions.jsonl'
    if qpath.exists() and roles.lines(qpath)!=qs: raise ValueError('Materials already frozen')
    SRC.prior.jsonl(qpath,qs)
    baseline={f:{k:models[f][k] for k in ('means','grand','slopes')} for f in ('H','U')}
    rs=RULES|dict(parent=close['run'],receipt=close['receipt'],forecasts=baseline,source_files=versions())
    prev=roles.read(prior.OUT/'plan.json'); qsha=file_sha(qpath)
    plan=prev|dict(title='固定绿色的新货箱家族中 B39/U16269 的原生单换、联合与缺蓝读出',
        objective='预报单元门与值对目标或竞争色的响应，检验无蓝文本中的编辑是否也推动蓝词。',
        hypothesis='固定绿色时有效门主要跟随蓝目标，U 对绿色目标的竞争身份也敏感；蓝词分数的大单换推动在无蓝组减弱。',
        principle='家族内交叉两种问法、两种配色和两个分配。旧模型系数冻结；自由生成后在同题末位置换入供体门或值。',
        criteria=RULES['behavior']+' '+RULES['lexical'],alternatives='竞争色调制、输出背景、末端饱和或对照实际剂量差。',
        dataset=dict(id='green-anchor-crate-seals',revision='1',case_count=len(qs),questions_file_sha256=qsha,content_sha256=qsha,
            split_manifest_sha256=digest([(q['family_id'],q['case_id']) for q in qs]),exposure=RULES['sample']),
        acquisition=prev['acquisition']|dict(seed=SEED,inputs_sha256=digest([q['token']['ids'] for q in qs]),questions_file_sha256=qsha,
            code_sha256=digest(versions()),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),
            capture=dict(layers=[39],targets=[f'B39/U{u}' for u in prior.UNITS],readouts=['last prompt token'],boundary='natural B39 G/U/A, final residual and vocabulary; single 16269 native G/U/GU plus matched actual displacements')),
        analysis=prev['analysis']|dict(method_version='b39-green-anchor-transfer.v1',selection=rs,scoring_sha256=digest(rs),code_sha256=digest(versions())),
        entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'])
    validate_plan(plan)
    if (OUT/'plan.json').exists() and digest(roles.read(OUT/'plan.json'))!=digest(plan): raise ValueError('Frozen plan changed')
    save(OUT/'plan.json',plan)
    print('frozen',len(qs),digest(plan),flush=True)

def context():
    path=Path(os.environ['AI2050_TEST_QUESTIONS'])
    work=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),4*2**30,operation='绿色前瞻采集')
    plan,pf,review=[roles.read(path.parent/n) for n in ('protocol.json','preflight.json','review.json')]
    if (pf['plan_sha256']!=digest(plan) or plan['analysis']['selection']['source_files']!=versions()
            or file_sha(path)!=plan['dataset']['questions_file_sha256'] or not review.get('server_run_id')):
        raise ValueError('Freeze/registration changed')
    return work,roles.lines(path),plan['analysis']['selection'],review['server_run_id']

def vocabulary(logits,words):
    z=logits.astype(float)
    partition=float(np.logaddexp.reduce(z))
    out={}
    for color,ii in words.items():
        group=float(np.logaddexp.reduce(z[ii]))
        out[color]=dict(raw=group,logp=group-partition,tokens=[float(z[k]) for k in ii])
    return dict(groups=out,top=int(z.argmax()),logZ=partition)

def edits(m,layer,qs,work,ix,rs):
    t=m.t
    with np.load(work/f'clean-{ix:03d}.npz',allow_pickle=False) as z:
        assert z['case_ids'].tolist()==[q['case_id'] for q in qs]
        mid,post,base,gua=[t.from_numpy(z[k]).cuda().bfloat16() for k in ('mid','post','r','gua')]
        logits=z['logits']
    batch=t.arange(4,device='cuda')
    site=(batch,t.tensor([q['token']['read'] for q in qs],device='cuda'))
    dense=mid.new_zeros((4,SRC.PAD,mid.shape[-1]))
    def write(a):
        dense[site]=a
        return post+layer.mlp.down_proj(dense)[site]
    def output(y):return prior.old.cross.cpu(m.logits(y))
    if not t.equal(write(mid),base) or not np.array_equal(output(base),logits):
        raise ValueError('Natural residual/vocabulary mismatch')
    g,u,a=gua.unbind(1); h=layer.mlp.act_fn(g)
    if not t.equal(h*u,a) or not t.equal(a,mid[:,prior.UNITS]):
        raise ValueError('Native G/U/A mismatch')
    fields={}
    for arm,exchange in [('G',h[batch^1,3]*u[:,3]),('U',h[:,3]*u[batch^1,3]),('GU',a[batch^1,3])]:
        activation=mid.clone();activation[:,16269]=exchange
        y=write(activation); dy=y.float()-base.float()
        ctrl=SRC.rotated(base,dy); dc=ctrl.float()-base.float()
        ze,zc=output(y),output(ctrl)
        activation[:,16269]=mid[:,16269]
        restored=write(activation)
        if not t.equal(restored,base) or not np.array_equal(output(restored),logits):
            raise ValueError('Restored native residual/logits differ')
        fields[arm]=prior.old.cross.cpu(dy);fields['control_'+arm]=prior.old.cross.cpu(dc)
        for j,q in enumerate(qs):
            dose=float(dy[j].norm()); neg=float(dc[j].norm())
            rs[q['case_id']]['effects'][arm]=dict(native=vocabulary(ze[j],q['all_choices']),control=vocabulary(zc[j],q['all_choices']),
                dose=dose,control_dose=neg,matched=dose>=.01 and .9*dose<=neg<=1.1*dose,restored=True)
    name=f'write-{ix:03d}.npz'
    np.savez_compressed(work/name,case_ids=[q['case_id'] for q in qs],**fields)
    for j,q in enumerate(qs):rs[q['case_id']].update(donor=qs[j^1]['case_id'],write_file=name,missing=None)
    return name

def ci(v):
    a=np.array(v,float)
    draws=np.random.default_rng(SEED).integers(len(a),size=(80000,len(a)))
    return np.quantile(a[draws].mean(1),[.025/8,1-.025/8]).tolist()

def cell(values,expect):
    measured=[(case,v) for case,v in values if v is not None]
    hits=[];miss=[]
    for case,v in measured:
        (hits if (v>.5 if expect=='positive' else abs(v)<=.5) else miss).append(case)
    vals=[v for _,v in measured]; bounds=ci(vals) if len(vals)>=24 else None
    return dict(n=len(vals),hits=len(hits),mean=float(np.mean(vals)) if vals else None,ci=bounds,expect=expect,
        passed=bool(len(hits)>=24 and bounds and (bounds[0]>.5 if expect=='positive' else min(bounds)>-.5 and max(bounds)<.5)),
        counterexamples=miss,missing=[c for c,v in values if v is None])

def summarize(rs):
    result={}; rows=list(rs.values())
    for frame in FRAMES:
        families={}
        for r in rows:
            if r['frame']==frame:families.setdefault(r['family_id'],{})[r['target']+r['rival']]=r
        if len(families)!=32 or any(len(c)!=4 for c in families.values()):raise ValueError('Missing family')
        for a,b,field,expect in [('蓝绿','黄绿','H','positive'),('蓝绿','黄绿','U','positive'),('绿蓝','绿黄','H','equivalent'),('绿蓝','绿黄','U','positive')]:
            values=[(c[a]['case_id'],c[a]['unit'][field]-c[b]['unit'][field]) for c in families.values()]
            result[frame+' '+a+'-'+b+' '+field]=cell(values,expect)
        for pair in ['蓝绿','绿蓝','黄绿','绿黄']:
            arm='G' if pair[0]=='绿' else 'U'
            vals=[];changed=0;bound=0
            for c in families.values():
                r=c[pair]; e=r['effects'][arm]
                vals.append((r['case_id'],e['native']['groups']['蓝']['raw']-e['control']['groups']['蓝']['raw'] if e['matched'] else None))
                changed+=int(e['native']['top']!=r['actual_token_id']);bound+=int(r['boundary'])
            result[frame+' '+pair+' 单换']=cell(vals,'positive' if '蓝' in pair else 'equivalent')|dict(boundary=bound,flips=changed)
    mse={}
    for f in FRAMES:
        subset=[r for r in rows if r['frame']==f]
        for field in ('H','U'):
            mse[f+' '+field]={k:float(np.mean([(r['predictions'][field][k]-r['unit'][field])**2 for r in subset])) for k in ('grand','target','rival','additive')}
    return dict(cells=result,frozen_mse=mse)

def worker():
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    work,qs,rules,run=context()
    report=dict(run_id=run,state='behavior',source_run=rules['parent'],behavior={})
    art={'scripts.zip':'script'}; records={}
    def flush():
        save(work/'conclusion.json',report)
        SRC.prior.jsonl(work/'case_results.jsonl',records.values())
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='important' if v=='native_field' else 'core') for k,v in art.items()]))
    flush()
    now=time.monotonic(); SRC.SOURCE=39
    SRC.prior.checked_model_snapshot()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')):
        m=Engine()
        try:
            with m.t.no_grad():
                for bi,chunk in enumerate(batched(qs,16)):
                    rows=list(chunk); checkpoint=work/f'behavior-{bi:02d}.json'
                    save(work/'active-batch.json',dict(key=checkpoint.name))
                    if not checkpoint.exists():
                        observations=[]; hashes={}
                        panels=SRC.panels_for(m,rows,time.monotonic(),True)
                        with m.block(39) as layer:
                            for pj,p in enumerate(panels):
                                raw=prior.old.last_layer(m,layer,p); name=f'clean-{4*bi+pj:03d}.npz'
                                tmp=work/(name+'.tmp.npz')
                                np.savez_compressed(tmp,case_ids=[q['case_id'] for q in p['rows']],logits=p['logits'],**raw)
                                tmp.replace(work/name); hashes[name]=file_sha(work/name)
                                margins=SRC.get_margins(p['logits'],p['rows'])
                                for i,(q,z,margin) in enumerate(zip(p['rows'],p['logits'],margins,strict=True)):
                                    target=q['expected']; rival=next(c for c in q['palette'] if c!=target)
                                    g,u,a=map(float,raw['gua'][i,:,3]); unit=dict(G=g,H=g/(1+np.exp(-g)),U=u,A=a)
                                    pred={}
                                    for field,coef in rules['forecasts'].items():
                                        pred[field]={k:coef['means'][k][c] for k,c in [('target',target),('rival',rival)]}
                                        pred[field].update(grand=coef['grand'],additive=float(np.dot(coef['slopes'],roles.design(target,rival))))
                                    token=int(z.argmax()); other=z.copy();other[q['choices'][target]]=-np.inf
                                    observations.append(dict(case_id=q['case_id'],family_id=q['family_id'],input=q['prompt'],frame=q['frame'],palette=q['palette'],
                                        target=target,rival=rival,length=q['length'],early=q['early'],run_id=run,position=q['token']['read'],token_id=q['token']['ids'][-1],
                                        actual_token_id=token,signed_margin=float(margin),correct_first_token=token in q['choices'][target],native_file=name,native_row=i,
                                        unit=unit,predictions=pred,clean=vocabulary(z,q['all_choices']),effects={},missing='等待全体行为门',
                                        boundary=bool(token in q['choices'][target] and other.argmax() in q['choices'][rival] and 0<margin<=1)))
                        del panels
                        SRC.generation(m,rows,observations,time.monotonic())
                        save(checkpoint,dict(run=run,rows=observations,files=hashes))
                    point=roles.read(checkpoint)
                    if point['run']!=run or [r['case_id'] for r in point['rows']]!=[q['case_id'] for q in rows]:raise ValueError('Checkpoint identity')
                    for name,sha in point['files'].items():
                        if file_sha(work/name)!=sha:raise ValueError('Checkpoint hash')
                        art[name]='native_field'
                    records.update({r['case_id']:r for r in point['rows']}); flush()
                    SRC.prior.progress('新货箱家族原生作答',bi+1,16,now,m)
                for f in FRAMES:
                    for p in PALETTES:
                        selected=[r for r in records.values() if r['frame']==f and r['palette']==p]
                        gate=SRC.prior.gate(selected); free={}
                        for length in ('standard','extended'):
                            for early in (True,False):
                                for c in p:
                                    part=[r for r in selected if (r['length'],r['early'],r['target'])==(length,early,c)]
                                    assert len(part)==8
                                    free[str((length,early,c))]=sum(int(r['free_correct']) for r in part)
                        report['behavior'][f+p]=dict(paired=gate,free=free,passed=gate['passed'] and min(free.values())>=6)
                if not all(v['passed'] for v in report['behavior'].values()):
                    for r in records.values():r['missing']='行为门未过；保留自然原场'
                    report['state']='behavior_gate_failed';flush();return
                report['state']='interventions';flush()
                with m.block(39) as layer:
                    for i,chunk in enumerate(batched(qs,4)):
                        save(work/'active-batch.json',dict(key=f'edit-{i}'))
                        art[edits(m,layer,list(chunk),work,i,records)]='native_field'
                        SRC.prior.progress('单元原生换入、等幅和恢复',i+1,64,now,m);flush()
                report.update(summarize(records),state='completed');flush()
        finally:m.close()

def collect():
    work,_,_,run=context()
    with ZipFile(work/'scripts.zip','x',compression=ZIP_DEFLATED) as z:
        for name in versions():z.write(ROOT/name,name)
    save(work/'conclusion.json',dict(state='starting',run_id=run))
    print('Starting registered native Qwen3-14B single-model run',flush=True)
    exits={}
    while True:
        child=subprocess.run([sys.executable,'-B','-u','-X','faulthandler',str(ENTRY),'worker'])
        if not child.returncode:return
        pos=work/'active-batch.json'; key=roles.read(pos)['key'] if pos.exists() else 'startup'
        exits[key]=exits.get(key,0)+1; save(work/'worker-exits.json',exits)
        if child.returncode&0xffffffff!=0xc0000005 or exits[key]>=3 or sum(exits.values())>=6:
            save(work/'failure.json',dict(run=run,key=key,exit=child.returncode));raise RuntimeError(f'Worker exit {child.returncode} at {key}')

if __name__=='__main__':
    {'freeze':freeze,'collect':collect,'worker':worker}[sys.argv[1]]()
