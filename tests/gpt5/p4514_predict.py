"""Cross-fit a held-family conditional response on stable natural flower pairs only."""
from p4514_base import *
UP=BASE14/'predict'
LEVELS=[0,8,14,19,23,25,27]
SPEC=dict(question='Predict U with actual two-head donor input fixed. Natural flower correct under both names x three frames for both species, 17 dyads from 15 families. Tiny sample, conditional known-stratum analysis; eligibility uses flower references, no outcome or logits as features. No fruit truth or claim of unseen aliases.',
    labels='U = change D(E27)-D(E25) on recipient B minus same change on recipient A, both with absolute donor B-A, flower receivers and flower donors. Ten centered coordinates. S is receiver mean. Evaluate both precisions. D and T use original within-frame name crossover pins.',
    model='On other-family card only fit kernel ridge, no intercept, normalized input dot products and lambda .25; train native and score on three frames x two precisions. U predicted by product of natural donor B-A head kernel and receiver B-A kernel (last name, part, end and flower-fruit endpoint difference). No raw intervention state as input. Use hs0,8,14,19,23,25,27. Secondary receiver-features-only approximation replaces donor by corresponding end-state difference. Primary folds withhold entire recipient name register from training, pooling both donor names. Secondary pool all registers. S control uses donor only. Inputs at B28/H6 & B30/H5 are conditional, never called pre-B28 prediction.',
    rule='U cross-register R>.1 and gain>=.05 lower>0 vs zero, length, spelling, embedding, donor-only and permuted receiver orientation (deterministic signs seed4514), for all six frame x precision panels and both held recipient names positive, C across precision>.5 lower>0 and across receiver names>.3 lower>0 on same subset. Pooled registers diagnostic only. No parameter intervention if fails, no independent replication. Conditioned on fixed training rule.')
def signals14(q,keep):
    target={}
    for m in ['native','tail32']:
        raw=np.concatenate([np.load(root/'scores.npz')[m] for root in [D13,FD13]])
        z=color(raw).reshape(3,85,2,4,32,4,10)[:,:,0]
        y=np.stack([crossed(p[:,:,:,1]-p[:,:,:,0],(1,3)) for p in z])[:,keep]
        target[m]=dict(U=y[:,:,1]-y[:,:,0],S=y.mean(2))
    H=[]
    for l in [28,30]:
        v=np.concatenate([np.load(probe.D/f'head{l}.npy')[:,0,:128],np.load(FD13/f'head{l}.npy')])
        H.append(f64(v).reshape(3,85,2,2,2,128)[:,keep,0])
    h=np.concatenate(H,-1)
    return target,units14(h[:,:,1]-h[:,:,0])
def kernels(h,x):
    # (query frame, genus, receiver register, donor register, training genus, train receiver, train donor)
    n=h.shape[1]
    k=np.einsum('fndv,mjv->fndmj',h,h[0])[:,:,None,:,:,None,:]
    if x is None:return np.broadcast_to(k,(3,n,2,2,n,2,2))
    r=np.einsum('fnrv,miv->fnrmi',x,x[0])[:,:,:,None,:,:,None]
    return k*r
def forecast(K,f,y,other):
    n=len(f);out=np.zeros((3,n*4,10));kk=K.reshape(3,4*n,4*n)
    labels=y[0].reshape(n*4,10)
    for key in set(f):
        for r in ([0,1] if other else [None]):
            train=np.repeat(f!=key,4);test=~train
            if r is not None:
                m=(np.arange(4*n)//2)%2==r
                train&=~m;test&=m
            g=kk[0,train][:,train];g.flat[::len(g)+1]+=.25
            out[:,test]=kk[:,test][:,:,train]@np.linalg.solve(g,labels[train])
    return out.reshape(3,n,2,2,10)
def prediction(q,log):
    g=grid14(q);_,_,known=baseline14(q);keep=known.all(1)
    f=fam(q)[keep];n=len(f);draw=draw14(f)
    need(n==17 and len(set(f))==15,'eligible')
    T,h=signals14(q,keep)
    reliability={};rows=[];cases=[];out={}
    for j,fr in enumerate(FS):
        for kind in ['U','S']:
            x=T['native'][kind][j];y=T['tail32'][kind][j]
            rel=lambda a,b:ratio(norm(a)+norm(b)-norm(a-b),norm(a)+norm(b),f)
            reliability[fr+'_'+kind]=dict(precision=rel(x,y),native=rel(x[:,0],x[:,1]),tail32=rel(y[:,0],y[:,1]))
    def diff(v):
        z=units14(v[keep,1]-v[keep,0])
        return np.broadcast_to(z,(3,*z.shape)).astype(float)
    v=spell14(g);v.pop('tokens')
    v['embedding']=f64(load_trace(0)['name']).reshape(2,85,2,2,2,-1)[0,:,0]
    ctrl={k:kernels(h,diff(x)) for k,x in v.items()}
    ctrl['donor']=kernels(h,None)
    signs=np.random.default_rng(4514).choice([-1.,1.],size=(1,n,1,1))
    controls={}
    for other in [True,False]:
        controls[other]={k:forecast(x,f,T['native']['U'],other) for k,x in ctrl.items()}
        controls[other]['zero']=np.zeros_like(T['native']['U'])
    def evaluate(name,k,other,controls,kind='U'):
        pref=('opposite_' if other else 'pooled_')+name
        pred=forecast(k,f,T['native'][kind],other)
        report=out[pref]={}
        for j,fr in enumerate(FS):
            for m,d in T.items():
                t=d[kind][j];x=pred[j]
                r={c:trial12(draw,t,x,y[j]) for c,y in controls.items()}
                fit=next(iter(r.values()))['R'][0];g0=min(a['gain'][0] for a in r.values())
                lb=min(a['gain'][1] for a in r.values())
                reg=[float(score0(t[:,i],x[:,i])) for i in [0,1]]
                rel=reliability[fr+'_'+kind];prec=rel['precision']
                gate=bool(prec[0]>.5 and prec[1]>0 and rel[m][0]>.3 and rel[m][1]>0)
                good=bool(fit>.1 and min(reg)>0 and g0>=.05 and lb>0 and gate)
                report[m+fr]=dict(test=r,register=reg,passed=good)
                rows.append(dict(test=pref,frame=fr,mode=m,target=kind,R=fit,minGain=g0,minLow=lb,
                    taxon=reg[0],common=reg[1],reliable=gate,passed=good))
                for i in range(n):
                    cases.append(dict(case=pref+'_'+m+fr+'_'+str(i),family=f[i],genus=int(np.flatnonzero(keep)[i]),
                        den=norm(t)[i],err=norm(t-x)[i]))
    for other in [True,False]:
        evaluate('shared',ctrl['donor'],other,{'zero':controls[other]['zero']},'S')
    for l in LEVELS:
        a,p,e=field14(l)
        feats=[a[:,:,0],p[:,:,0],e[:,:,0],e[:,:,0]-e[:,:,1]]
        for site,x in zip(['name','part','end','difference'],feats):
            if l==0 and site!='name':continue
            u=units14(x[:,keep,1]-x[:,keep,0]).astype(float)
            for other in [True,False]:
                c=dict(controls[other],random=forecast(kernels(h,u*signs),f,T['native']['U'],other))
                evaluate(site+str(l),kernels(h,u),other,c)
                if site=='end':evaluate('earlyBoth'+str(l),kernels(u,u),other,c)
        log('hs'+str(l),LEVELS.index(l)+1,len(LEVELS))
    return dict(eligibility=np.flatnonzero(keep).tolist(),reliability=reliability,models=out),cases,rows
if __name__=='__main__':stage14(UP,prediction,SPEC)
