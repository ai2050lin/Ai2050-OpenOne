"""Registered retrospective diagnostic; never changes the source archive."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import sys, json, shutil, traceback, time, re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import Client, runtime_identity, digest, file_sha, save, validate_plan
from deploy.storage_policy import check_write,checked_dir
START=time.monotonic()
BASE=ROOT/'tests/gpt5/result'
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def step(s,i,n):
    d=time.monotonic()-START
    line=f'{s} {i}/{n} elapsed={d:.1f}s ETA={d*(n-i)/max(i,1):.1f}s'
    print(line,flush=True)
    with (OUT/'output.log').open('a',encoding='utf8') as f:print(line,file=f,flush=True)
def bf(bits):
    assert bits.dtype==np.uint16
    return (bits.astype(np.uint32)<<16).view(np.float32)
def fit_heat(q,src,f):
    cases=q['cases']
    # Role x assignment interaction, conditional on pair. Keep both orders distinct as a check.
    sign=np.array([1-2*(r['role']^r['swap']) for r in cases],np.float32)
    masks=np.array([[r['pair']==p and r['order']==o for r in cases] for p in range(2) for o in range(2)])
    assert (masks.sum(1)==32).all()
    with np.load(src/'native.npz') as z:
        seq=z['fields'];select=z['select']; vo=z['vo'];pr=z['prob']
    direct=vo.sum(-1).mean(1)
    # 41 x six positions x D. No sorting, truncation, PCA or peak suppression.
    base=[]; standardized=[]; strength=[]; raw=[]; by_order=[]
    for i,h in enumerate(seq):
        H=bf(h)
        avg=np.einsum('bn,nkd->bkd',masks*sign,H)/32
        scale=H.std(axis=0)
        avg=avg.reshape(2,2,*H.shape[1:])
        y=avg.mean(1)
        raw.append(H.mean(0));base.append(y)
        standardized.append(y/np.maximum(scale,1e-6))
        by_order.append(avg[:,:,-1])
        strength.append(np.linalg.norm(y,axis=-1))
        if i%10==0:step('all coordinates',i+1,len(seq))
    raw,base,standardized,strength,by_order=map(np.asarray,(raw,base,standardized,strength,by_order))
    m0,m1=by_order[:,:,0],by_order[:,:,1]
    sim=(m0*m1).sum(-1)/np.maximum(np.linalg.norm(m0,axis=-1)*np.linalg.norm(m1,axis=-1),1e-10)
    assert np.isfinite(standardized).all()
    np.savez_compressed(OUT/'map.npz',mean=raw,contrast=base,zcontrast=standardized,
          rms=np.sqrt((base**2).mean(-1)),order_cos=sim,query_by_order=by_order,select=select,vo_read=direct)
    # Exact single illustrative case plus an unsorted heat map over all axes, log scaled only in display.
    ex=next(i for i,r in enumerate(cases) if r['entity']=='西瓜' and r['frame']==1 and r['pair']==1 and r['swap']==1 and r['order']==0 and r['role']==1)
    for i in range(len(seq)):
        print(json.dumps(dict(case_id=f'layer{i}',source=cases[ex]['case_id'],order_cos=sim[i].tolist(),l2=strength[i].tolist())),file=f)
    np.savez_compressed(OUT/'example.npz',raw=seq[:,ex],prob=pr[:,ex],vo=vo[:,ex])
    a=np.unravel_index(select.argmax(),select.shape)
    return dict(example=cases[ex]['text'],shape=list(base.shape),top_select=list(map(int,a)),direct_at_top=float(direct[a]),
       final_norms=strength[-1].tolist(),order_cos_at_end=sim[-1].tolist(),order_cos_at_head=sim[a[0]+1].tolist(),
       note='exploratory pilot. [state,pair,position,coordinate]. zcontrast divides by overall SD. positions are mention-order. VO projected without RMS denominator.')
def inputs(cases):
    # Handwritten role parser: no IDs, target answers, flags, logits or hidden activations used as predictors.
    uv=[];position=[]
    for r in cases:
        ctx=r['context']; suffix=r['text'][len(ctx):]
        colors=re.findall('「([红黄绿黑])」',ctx)
        a,b=sorted(r['parts'],key=ctx.index)
        assert len(colors)==2 and ((a in suffix)^(b in suffix))
        uv.append(['红黄绿黑'.index(c) for c in colors])
        position.append(1 if a in suffix else -1)
    u,v=np.eye(4,dtype=np.float32)[np.array(uv)].transpose(1,0,2)
    s=np.array(position,np.float32)[:,None]
    f=np.array([r['frame'] for r in cases])
    frame=np.eye(6,dtype=np.float32)[f]
    size=np.array([len(r['ids'])/32 for r in cases],np.float32)[:,None]
    main=np.concatenate((np.ones_like(s),size,frame,s,u,v),axis=1)
    return main,np.concatenate((main,s*(u-v)),axis=1),np.where(s>0,u,v).argmax(1),v.argmax(1)
def predict(q,src,f,compact=False):
    cases=q['cases']
    records=[json.loads(x) for x in (src/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    assert all(r['case_id']==a['case_id'] for r,a in zip(cases,records,strict=True))
    logits=np.array([r['logits'] for r in records],np.float32)
    logits-=logits.mean(1,keepdims=True)
    with np.load(src/'query.npz') as z:y=bf(z['last'])
    main,inter,oracle,recent=inputs(cases)
    if compact:
        main=np.column_stack((main[:,0],main[:,8:]))
        inter=np.column_stack((inter[:,0],inter[:,8:]))
    # Only after creating features, check the fallible external parser against answers.
    assert np.all(oracle==['红黄绿黑'.index(r['answer']) for r in cases])
    frames=np.array([r['frame'] for r in cases])
    pair=np.array([r['pair'] for r in cases])
    split=np.array([r['split'] for r in cases])
    names=np.array([r['entity'] for r in cases])
    train=split=='discover'
    seen=list(dict.fromkeys(names[train]))
    assert len(seen)==16
    masks={k:split==k for k in ('confirm','lock','combo','frame','cross')}
    masks['novel3']=(frames>=4)&(pair>=4)&(~np.isin(names,seen))
    masks['novel3_lock']=masks['novel3']&np.isin(names,names[split=='lock'])
    masks['novel3_confirm']=masks['novel3']&np.isin(names,names[split=='confirm'])
    assert masks['novel3'].sum()==1024
    c=q['design']['selection']['candidate']['coord']
    actual=logits.argmax(1)
    unique=(logits==logits.max(1,keepdims=True)).sum(1)==1
    result={}; saved={}
    def fit(X,use,testsets,label):
        x=X[use].astype(float)
        inv=np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]),x.T).astype(np.float32)
        b=inv@y[use];g=inv@logits[use]
        h0=y[use].mean(0);g0=logits[use].mean(0)
        result[label]=dict(ntrain=int(use.sum()),features=X.shape[1],rank=int(np.linalg.matrix_rank(x)),splits={})
        pred=X@g
        if label in ('main','inter'):
            saved[label+'_h']=b;saved[label+'_l']=g;saved[label+'_coord']=X@b[:,c];saved[label+'_out']=pred
        for key,idx in testsets.items():
            p=X[idx]@b
            def rel(a,b,ref):
                return float(np.sum((a-b)**2,dtype=float)/np.maximum(np.sum((a-ref)**2,dtype=float),1e-20))
            hit=(pred[idx].argmax(1)==actual[idx])&unique[idx]
            w=(oracle[idx]==actual[idx])&unique[idx]
            z=dict(n=int(idx.sum()),hsse=rel(y[idx],p,h0),lsse=rel(logits[idx],pred[idx],g0),
                   coord_sse=rel(y[idx,c],p[:,c],h0[c]),agree=float(hit.mean()),both=float(hit.reshape(-1,2).all(1).mean()),
                   parser=float(w.mean()),recent=float(((recent[idx]==actual[idx])&unique[idx]).mean()),ties=int((~unique[idx]).sum()))
            result[label]['splits'][key]=z
    fit(main,train,masks,'main');fit(inter,train,masks,'inter')
    step('prediction',2,8)
    for j,(n,k,l) in enumerate([(4,4,4),(8,4,4),(16,2,4),(16,3,4),(16,4,1),(16,4,2)]):
        keep=train&np.isin(names,seen[:n])&(pair<k)&(frames<l)
        fit(inter,keep,{'novel3':masks['novel3']},f'e{n}p{k}f{l}')
        step('prediction',3+j,8)
    result['coord']=c
    result['discovery_by_frame']={str(t):int(((actual==oracle)&unique)[train&(frames==t)].reshape(-1,2).all(1).sum()) for t in range(4)}
    result['discovery_contexts']={str(t):int((train&(frames==t)).sum()//2) for t in range(4)}
    np.savez_compressed(OUT/'map.npz',**saved)
    for j,r in enumerate(cases):
        print(json.dumps(dict(case_id=r['case_id'],split=r['split'],coord=float(y[j,c]),
            predicted_coord=float(saved['inter_coord'][j]),predicted_logits=saved['inter_out'][j].tolist(),
            unique=bool(unique[j]),match=bool(unique[j] and actual[j]==saved['inter_out'][j].argmax()))),file=f)
    return result

def main():
    global OUT
    tag,mode,run=sys.argv[1:4]
    assert mode in ['heat','predict','compact']
    src=BASE/'routine-work'/run
    OUT=BASE/'p4429'/(tag+'-'+mode)
    check_write(OUT,300*2**20)
    assert not OUT.exists()
    par=read(src/'server-receipt.json')
    assert par['readback_verified'] and par['archive_state']=='server_verified'
    plan=read(src/'protocol.json')
    assert digest(plan)==par['plan_sha256']
    script=Path(__file__).resolve()
    pilot=mode=='heat'
    assert plan['analysis']['selection']['parameters']['stage']==('pilot' if pilot else 'natural')
    sid=par['run_id']
    title=('六位置原坐标条件交互热图，按语序拆解' if pilot else '冻结外部句法解析器，留实体、句式和配对预测坐标与输出')
    crit=('Pilot exploration only. Mean of (role sign x mapping sign) h by pair, mention order held fixed. Also SD scaling. Cosine across orders on query end only.' if pilot else
          'Descriptive external surrogate, not unique or independently confirmed. Nonpilot discover only. Ridge .01 main (length,frame,first and second colour, position of named part) vs add position times colour difference. Centered four logits, state and single coordinate SSE divided by training-mean SSE. Both SSE ratios should decrease and agreement increase on novel3 (unseen entities x frames 4/5 x colour pairs 4/5), separable axis diagnostics, ties fail. Fixed feature budget 17 vs 21. Training entities 4/8/16, frames 1/2/4, pairs 2/3/4. Earlier behavior may be known. Never use answer or target activation to predict.')
    if mode=='compact':
        title='诊断新句式截距外推，移除句式和长度'
        crit=crit.replace('length,frame,','').replace('17 vs 21','10 vs 14')+' Post hoc sensitivity only, rerun unchanged split after dropping length and all frame columns. Compare H errors to previous raised values. No lockbox promotion.'
    plan.update(title='P4429 '+tag+' '+title,objective=title,criteria=crit,
        hypothesis='问到哪个部位和两个颜色的相对排列有交互，换序后仍可沿用。',
        principle='复用同一采集的完整坐标和文本，比较角色与归属交互和较简单的基线。无模型重跑。',
        alternatives='表面词形、训练均值、最近色、词序、位置和手工解析器本身已解题。',
        analysis=dict(method_version=tag+'-'+mode,code_sha256=file_sha(script),scoring_sha256=digest(crit),
         selection=dict(source=sid,manifest=par['manifest_sha256'],runtime=digest(runtime_identity()),criteria=crit),
         required_artifact_roles=['native_field','case_results']))
    for key in ('execution_args','entrypoint_sha256','questions_file_sha256'):plan.pop(key,None)
    validate_plan(plan)
    client=Client(token_file=Path(sys.argv[4]))
    pf=client.preflight(plan)
    checked_dir(OUT,300*2**20);save(OUT/'preflight.json',pf)
    rid='p4429-'+tag+'-'+mode+'-'+str(time.time_ns())
    record=client.start(pf,rid,'analysis_only','新句式上预测误差超出均值，移除长度与句式列查明外推敏感度，事后诊断。' if mode=='compact' else '增加全坐标交互和外部预测误差度量，仅复用自己的单次采集，历史结果保持原状。',sid)
    assert record['id']==rid and record['state']=='running'
    save(OUT/'protocol.json',plan)
    save(OUT/'reproducibility.json',dict(source=sid,run_id=rid,identity=runtime_identity(),server=record['preflight_id'],mode=mode))
    shutil.copyfile(script,OUT/'test.py');shutil.copyfile(src/'questions.json',OUT/'questions.json')
    status='failed'
    try:
        step('hash',0,1)
        for name in ['questions.json','native.npz' if pilot else 'query.npz','case_results.jsonl']:
            assert next(f['sha256'] for f in par['artifacts'] if f['name']==name)==file_sha(src/name)
        q=read(OUT/'questions.json')
        with (OUT/'case_results.jsonl').open('w',encoding='utf8') as f:
            report=fit_heat(q,src,f) if pilot else predict(q,src,f,mode=='compact')
        status='completed'
    except BaseException:
        report=dict(error=traceback.format_exc())
        print(report,flush=True)
        raise
    finally:
        step(status,1,1)
        save(OUT/'conclusion.json',report)
        roles={'protocol.json':'protocol','questions.json':'questions','test.py':'script','reproducibility.json':'reproducibility',
               'output.log':'log','conclusion.json':'results','case_results.jsonl':'case_results','map.npz':'derived','example.npz':'derived'}
        manifest=OUT/'archive-files.json'
        save(manifest,dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (OUT/k).exists()]))
        receipt=client.submit(rid,manifest,status,json.dumps(report if pilot or status=='failed' else report['inter']['splits']['novel3'],ensure_ascii=False))
        print(rid,receipt['archive_state'],receipt['readback_verified'])
if __name__=='__main__':main()
