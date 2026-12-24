"""Reconcile results from actual token choices, incidence and gradient products."""
from p4609_panel import *
import numpy as np
from collections import defaultdict
B=P/'p4610'
def check():
    for stage in ['trace1','lead1','common1','triple1','end1','test1','transfer1']:
        d=B/stage
        for k,h in read(d/'done.json').items():assert sha(d/k)==h,k
        plan=read(d/'plan.json')
        for k,h in plan['code'].items():assert sha(Path(__file__).with_name(k))==h,k
        for k,h in plan['docs'].items():assert sha(B/k)==h,k
    err=0;num=0
    report=read(B/'results.json')
    labels=[r['new']for r in read(R/'qwen.json')['pairs']]
    for label,raw in [('index',np.load(B/'end1/scores.npy')[:640]),('entry',np.load(B/'transfer1/transfer.npz')['scores'])]:
        v=raw.astype(float).reshape(-1,64,3,11)
        for arm,info in enumerate(report[label].values()):
            for i,row in enumerate(v[arm]):
                j=labels[i//2];m=row[:,j]-np.max(row[:,np.arange(11)!=j],1)
                err=max(err,float(abs(m[1:]-m[0]-info['effect'][i//2][i%2]).max()))
                num+=2
    p=np.load(B/'lock1/prediction.npz')
    actual=np.load(B/'actual.npy')
    with np.load(R/'qg2/factors.npz')as f:
        b=f['b'][24:,0].astype(float)
    dy=np.load(B/'end1/observed.npz')['grad'].astype(float)
    for r,(i,k,j,role,n)in enumerate(p['cases']):
        u=b[i,k];w=dy[j]
        v=np.linalg.norm(u@w.T)**2/np.linalg.norm(u@u.T)/np.linalg.norm(w@w.T)
        err=max(err,abs(v-actual[r,0]))
    assert err<.001
    # Diagnostic: collapse true & impostor role; no test label read at fitting.
    x=p['X'].copy();y=p['training'];x[:,0]+=x[:,1];x[:,1]=0
    train=x[:336];sd=train.std(0)
    a=np.clip((x-train.mean(0))/np.where(sd>1e-6,sd,1),-4,4);a[:,sd<=1e-6]=0
    blind=[]
    for size in [3,10,19,28]:
        z=a[:336,:size]
        c=np.linalg.solve(z.T@z+10*np.eye(size),z.T@(y-y.mean(0)))
        pred=a[336:,:size]@c+y.mean(0)
        blind.append(np.sqrt(np.mean((pred-actual)**2,0)).tolist())
    # Re-evaluate complete 101-pair pool independently, retain source indices, both tokenizers.
    d=P/'p4602';src=d/'grad1/local/base.npy';old=R/'more1/all.npy'
    assert sha(src)==read(d/'final.json')['files']['tests/gpt5/result/p4602/grad1/local/base.npy']
    assert sha(old)==read(R/'final.json')['files']['tests/gpt5/result/p4609/more1/all.npy']
    xs=read(d/'panel.json');assert sha(d/'panel.json')==read(d/'seal.json')['panel']
    ids=[0,1,3,4,6,7,9,10];q=np.load(src).reshape(101,16,11)[:,ids]
    both=np.stack([q,np.load(old)])
    toks=[Tokenizer.from_file(str(f/'tokenizer.json'))for f in (Q,G)]
    seen=defaultdict(list);details=[]
    for i,pair in enumerate(xs['pairs']):
        for k,v in enumerate(pair['ab']):
            scores=both[:,i,4*k:4*k+4];gold=pair['gold']
            names=v['names']
            tk=[[tok.encode(name,add_special_tokens=False).ids for name in names] for tok in toks]
            ok=(scores[:,:,gold]-np.delete(scores,gold,2).max(2))
            if not (ok>0).all() or any(set(l)&set(r)for l,r in tk):continue
            seen[i].append(v['id'])
            details.append(dict(obj=v['id'],names=names,group='flower',gold=gold,pair=i,family=pair['family'],genus=pair['genus'],tokens=tk,margins=ok.tolist(),texts=[xs['rows'][i*16+n]['text']for n in ids[4*k:4*k+4]]))
    common=read(B/'joint.json')
    plants=[v['obj']for v in common['joint'] if v['group']=='flower']
    unique=sorted(set(plants+[v['obj']for v in details]))
    bank=dict(phase4610=common,old_verified=details,same_old=[v for v in seen.values()if len(v)==2],unique_dual_name=unique,
        anchor=dict(qwen=sha(src),glm=sha(old),panel=sha(d/'panel.json')))
    write(B/'combined.json',bank)
    result=dict(answers=num,gradient_comparisons=len(actual),max_error=float(err),collapsed_role=blind,dual=unique,same=bank['same_old'])
    print(result);write(B/'audit.json',result)
if __name__=='__main__':
    check_write(B,2**24);check()
