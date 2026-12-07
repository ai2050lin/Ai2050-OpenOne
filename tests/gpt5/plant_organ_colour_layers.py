"""Locate a cross-genus predictive window in original Qwen3-14B paired organ trajectories."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

from colour_source_fallible_card import HERE,previous,routine,runtime_identity
from green_source_shape_technical import (CENTER, TOKEN_FILE, MDL, Center, Client, GpuLease, assert_closed,
    bounded_engine, checked_dir, digest, file_sha, read, save, snapshot, validate_plan)
import plant_organ_colour_communities as local
from real_object_color_material import COLORS
from white_source_shape_field_preflight import lines

OUT=HERE/'result/plant_organ_colour_layers_v1'
SCRIPT=HERE/'plant_organ_colour_layers.py'
METHOD='qwen14-plant-organ-first-predictive-update.v1'
LIMIT=720
SITES=('before_organ','organ','answer')


def prepare():
    checked_dir(OUT,2**30,operation='花果全层轨迹采集')
    proposal=read(OUT/'proposal.json')
    qs=[r for r in lines(local.SRC/'questions.jsonl') if r['task']=='colour' and
           (r['mode'],r['frame']) in (('common',0),('latin',1))]
    qmap={(r['family_id'],r['mode'],r['part']):r for r in qs}
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    for row in qs:
        a=row['input_ids']
        other='fruit' if row['part']=='flower' else 'flower'
        b=qmap[row['family_id'],row['mode'],other]['input_ids']
        ix=[j for j,(v,w) in enumerate(zip(a,b)) if v!=w]
        if len(a)!=len(b) or len(ix)!=1 or tok.decode([a[ix[0]]]).strip()!=row['part'] or ix[0]<=0:
            raise ValueError('Invalid one-token organ contrast')
        row['sites']=[ix[0]-1,ix[0],len(a)-1]
    if len(qmap)!=176 or len(set(q['family_id'] for q in qs))!=44 or max(len(q['input_ids']) for q in qs)>208:
        raise ValueError('Prompt geometry differs')
    previous.write_jsonl(OUT/'questions.jsonl',qs)
    return qs,proposal


def launch():
    rows,prop=prepare()
    center,cli=Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if cli.request('/runs?method='+METHOD+'&limit=1')['total']:
        raise ValueError('Already registered; inspect registration')
    parent=read(local.OUT/'parent/server-receipt.json')
    live=cli.request('/runs/'+parent['run_id']+'/receipt?verify=true')
    expected={i['name']:i['sha256'] for i in live['artifacts']}
    if parent['receipt_sha256']!=live['receipt_sha256'] or any(file_sha(local.SRC/k)!=expected[k] for k in ('protocol.json','questions.jsonl','case_results.jsonl')):
        raise ValueError('Source mismatch')
    old=read(local.SRC/'protocol.json')
    acq=old['acquisition']
    if snapshot(MDL)!=acq['model_snapshot'] or file_sha(MDL/'tokenizer.json')!=acq['tokenizer_sha256']:
        raise ValueError('Model identity mismatch')
    code=file_sha(SCRIPT)
    qsha=file_sha(OUT/'questions.jsonl')
    opts=dict(proposal=prop,budget_seconds=LIMIT,authorization='Researcher requested this run directly under AGENTS.md 0.13, within three hours.',
        parent=parent['receipt_sha256'],choices=old['analysis']['selection']['choices'],colours=COLORS,
        dependency_hashes={p.name:file_sha(p) for p in (local.SCRIPT,HERE.parent/'glm5/kv_bf_q14.py',HERE/'c022_bounded_bf16_reader.py')})
    plan=old|dict(title='同一植物问花或果时的全层原生状态与跨属预测起点',
        objective=prop['question'],hypothesis='An early direct readout of context-dependent shifts at the changed organ or final token generalizes across genera and name/frame.',
        principle=prop['capture'],criteria=prop['scoring'],alternatives='Readout orientation and generic organ priors, formatter, later contextual recalculation.',
        dataset=old['dataset']|dict(id='plant-alias-organ-open-paired-fields',case_count=len(rows),questions_file_sha256=qsha,content_sha256=qsha,split_manifest_sha256=digest([q['case_id'] for q in rows]),exposure=prop['material']),
        acquisition=acq|dict(code_sha256=code,entrypoint_sha256=code,questions_file_sha256=qsha,environment_sha256=digest(runtime_identity()),
            inputs_sha256=digest([q['input_ids'] for q in rows]),generation=dict(script_args=['worker'],greedy_steps=1,batch=8,width=208),
            capture=dict(layers=list(range(41)),readouts=list(SITES),boundary='hs0 embedding and each block output at three registered actual input positions, BF16 plus final native eleven-colour grouped logits and unrestricted first token.')),
        analysis=dict(method_version=METHOD,selection=opts,scoring_sha256=digest(opts),code_sha256=code,
            required_artifact_roles=['questions','results','case_results','native_field','reproducibility','log']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    save(OUT/'preflight.json',cli.preflight(plan))
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.,
        archive_decision='new_acquisition',archive_reason='Only terminal fields existed; natural pre/post-cue and answer trajectories first measured on identical open prompts.',
        archive_source_run_id='',center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def capture(work,qs,choices,manifest,start):
    import torch as t
    sys.path.insert(0,str(HERE.parent/'glm5'))
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    if not t.cuda.is_available() or not t.cuda.is_bf16_supported():
        raise ValueError('Native BF16 CUDA unavailable')
    clean=[]
    with GpuLease(),t.inference_mode():
        m=bounded_engine(Engine)()
        try:
            chunks=[]
            for off in range(0,len(qs),8):
                batch=qs[off:off+8]
                if len(batch)!=8:
                    raise ValueError('Unexpected batch size')
                ids=t.full((8,208),m.tok.pad_token_id,dtype=t.long,device='cuda')
                valid=t.zeros_like(ids,dtype=t.bool)
                places=[]
                for j,q in enumerate(batch):
                    n=len(q['input_ids'])
                    ids[j,-n:]=t.as_tensor(q['input_ids'],device='cuda')
                    valid[j,-n:]=True
                    places.append([208-n+k for k in q['sites']])
                sites=t.tensor(places,device='cuda')
                row=t.arange(8,device='cuda')[:,None]
                h=m.decoder.embed_tokens(ids)
                data=np.empty((8,41,3,m.width),dtype='<u2')
                data[:,0]=h[row,sites].contiguous().view(t.uint16).cpu().numpy()
                pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                mask=valid[:,None,None,:]&t.ones((208,208),device='cuda',dtype=t.bool).tril()
                chunks.append(dict(x=h.cpu(),sites=sites,pos=pos,mask=mask,data=data))
            for b in range(40):
                if monotonic()-start>LIMIT-25:
                    raise TimeoutError('Native budget exhausted')
                with m.block(b) as layer:
                    for c in chunks:
                        h=c['x'].cuda()
                        q,k,v=m.qkv(layer,h,m.rope(h,c['pos']))
                        y=m.residual(layer,h,m.attention(layer,q,k,v,c['mask']))
                        c['data'][:,b+1]=y[row,c['sites']].contiguous().view(t.uint16).cpu().numpy()
                        c['x']=y.cpu() if b<39 else None
                        if b==39:
                            logits=m.logits(y[:,-1].contiguous())
                            scores=t.stack([logits[:,g].float().logsumexp(-1) for g in choices],-1)
                            clean.extend(zip(logits.argmax(-1).tolist(),scores.tolist()))
                if b%5==0 or b==39:
                    progress('Flower/fruit BF16 sites',b+1,40,start,m)
        finally:
            m.close()
    for j,c in enumerate(chunks):
        path=f'fields-{j:02}.npz'
        batch=qs[8*j:8*j+8]
        np.savez_compressed(work/path,case_ids=[q['case_id'] for q in batch],hs=c['data'],sites=[q['sites'] for q in batch])
        manifest(path,'native_field')
    return clean


def predict(x,y,other):
    a=x-x.mean(0)
    denom=(a*a).sum()
    scale=np.sum(a*(y-y.mean(0)))/denom if denom>1e-16 else 0.
    return y.mean(0)+scale*(other-x.mean(0))


def evaluate(work,qs,clean,choices):
    rows=[dict(case_id=q['case_id'],family_id=q['family_id'],mode=q['mode'],frame=q['frame'],part=q['part'],sites=q['sites'],
               top=ans[0],scores=ans[1]) for q,ans in zip(qs,clean)]
    previous.write_jsonl(work/'case_results.jsonl',rows)
    source={r['case_id']:r for r in lines(local.SRC/'case_results.jsonl')}
    head_weights=sorted({v for g in choices for v in g})
    w=local.matrix('lm_head.weight',head_weights)*local.matrix('model.norm.weight')
    groups=[[head_weights.index(v) for v in g] for g in choices]
    eps=read(MDL/'config.json')['rms_norm_eps']
    def decode(b):
        x=local.unpack(b)
        z=(x@w.T)*(np.mean(x*x,-1,keepdims=True)+eps)**-.5
        v=np.stack([logsumexp(z[...,g],axis=-1) for g in groups],-1)
        return v-v.mean(-1,keepdims=True)
    all_s=[]
    prefix={}
    for j in range(0,len(qs),8):
        with np.load(work/f'fields-{j//8:02}.npz',allow_pickle=False) as f:
            if f['case_ids'].tolist()!=[q['case_id'] for q in qs[j:j+8]]:
                raise ValueError('Trajectory case ID mismatch')
            hs=f['hs']
            all_s.extend(decode(hs))
            for i,q in enumerate(qs[j:j+8]):
                prefix[q['case_id']]=digest(hs[i,:,0].tobytes().hex())
    v=np.stack(all_s)
    lookup={(q['family_id'],q['mode'],q['part']):i for i,q in enumerate(qs)}
    y=np.array([a[1] for a in clean])
    y-=y.mean(1,keepdims=True)
    original=np.array([source[q['case_id']]['color_scores'] for q in qs])
    original-=original.mean(1,keepdims=True)
    diff=float(np.max(np.abs(original-y)))
    raw_matches=sum(source[q['case_id']]['first_token_id']==a[0] for q,a in zip(qs,clean))
    prefix_matches=sum(prefix[qs[i]['case_id']]==prefix[qs[lookup[(g,m,'fruit')]]['case_id']] for (g,m,p),i in lookup.items() if p=='flower')
    cal=diff<=.51 and raw_matches>=.98*len(qs) and prefix_matches==len(qs)//2
    pairs={}
    for stage in ('discovery','held'):
        for mode in ('common','latin'):
            names=sorted(q['family_id'] for q in qs if (q['cohort'],q['part'],q['mode'])==(stage,'flower',mode))
            if len(set(names))!=22:
                raise ValueError('Expected disjoint groups of 22 genera')
            pairs[stage,mode]=np.array([[lookup[g,mode,p] for p in ('flower','fruit')] for g in names])
    tr=pairs['discovery','common']
    xtr=v[tr[:,1]]-v[tr[:,0]]
    ytr=y[tr[:,1]]-y[tr[:,0]]
    if set(q['family_id'] for q in qs if q['cohort']=='discovery') & set(q['family_id'] for q in qs if q['cohort']=='held'):
        raise ValueError('Discovery and validation share a genus')
    mask=~np.eye(len(tr),dtype=bool)
    discovery={}
    for s,site in enumerate(SITES):
        crossval=[]
        for l in range(41):
            self_pred=np.stack([predict(xtr[ok,l,s],ytr[ok],one) for ok,one in zip(mask,xtr[:,l,s])])
            base=float(np.mean([np.abs(target-ytr[ok].mean(0)).mean() for ok,target in zip(mask,ytr)]))
            mae=float(np.abs(self_pred-ytr).mean())
            crossval.append(dict(hs=l,mae=mae,mean=base,eligible=mae<=.90*base))
        onset=next((i for i in range(39) if all(q['eligible'] for q in crossval[i:i+3])),None)
        discovery[site]=dict(discovery_cv=crossval,frozen_start_hs=onset)
    save(work/'discovery-windows.json',discovery)
    result={}
    for s,site in enumerate(SITES):
        onset=discovery[site]['frozen_start_hs']
        reports={}
        for mode in ('common','latin'):
            pairs_here=pairs['held',mode]
            x=v[pairs_here[:,1]]-v[pairs_here[:,0]]
            truth=y[pairs_here[:,1]]-y[pairs_here[:,0]]
            prior=np.abs(truth-ytr.mean(0)).mean(1)
            perlayer=[]
            for l in range(41):
                pred=predict(xtr[:,l,s],ytr,x[:,l,s])
                errs=np.abs(pred-truth).mean(1)
                delta=prior-errs
                n=int(np.count_nonzero(delta))
                p=min(1.,12*binomtest(int((delta>0).sum()),n,.5,alternative='greater').pvalue) if n else 1.
                perlayer.append(dict(hs=l,mae=float(errs.mean()),mean=float(prior.mean()),wins=int((delta>0).sum()),
                                     adjusted_p=p,passed=bool(errs.mean()<=.90*prior.mean() and p<=.05)))
            reports[mode]=perlayer
        passed=cal and onset is not None and all(reports[m][l]['passed'] for m in reports for l in range(onset,onset+3))
        result[site]=dict(**discovery[site],held=reports,passed=passed)
    np.savez_compressed(work/'layer-colour-readouts.npz',ids=[r['case_id'] for r in qs],scores=v,original=y)
    return dict(rows=len(rows),genera=44,calibrated=cal,original_first_matches=raw_matches,original_max_score_error=diff,prefix_equal_pairs=prefix_matches,sites=result)


def compute():
    start=monotonic()
    work=Path(os.environ['AI2050_TEST_WORK_DIR'])
    plan=read(OUT/'protocol.json')
    qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    policy=plan['analysis']['selection']
    if (file_sha(Path(__file__))!=plan['entrypoint_sha256'] or file_sha(qp)!=plan['dataset']['questions_file_sha256']
            or policy['budget_seconds']!=LIMIT or read(OUT/'proposal.json')!=policy['proposal']):
        raise ValueError('Frozen code, material or budget mismatch')
    qs=lines(qp)
    specs=[]
    def manifest(path,role):
        specs.append(dict(path=path,role=role,retention='important' if role=='native_field' else 'core'))
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=specs))
    shutil.copyfile(OUT/'proposal.json',work/'proposal.json')
    manifest('proposal.json','reproducibility')
    print('Start local BF16 trajectories 0/40 blocks, 176 prompts. Hard wall 720 seconds.',flush=True)
    choices=policy['choices']
    clean=capture(work,qs,choices,manifest,start)
    with threadpool_limits(limits=4):
        report=evaluate(work,qs,clean,choices)
    manifest('discovery-windows.json','reproducibility')
    manifest('layer-colour-readouts.npz','derived')
    save(work/'conclusion.json',report|dict(terminal='completed',elapsed_seconds=monotonic()-start))


if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='prepare':
        rows,_=prepare()
        print(len(rows),'frozen prompts')
    elif stage=='launch':
        raise SystemExit(launch())
    elif stage=='worker':
        try:
            subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'compute'],timeout=LIMIT,check=True)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
            save(Path(os.environ['AI2050_TEST_WORK_DIR'])/'conclusion.json',dict(terminal='interrupted',reason=type(exc).__name__))
            raise
    elif stage=='compute':
        compute()
