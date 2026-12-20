"""Name-token prediction of B28/30 V and conditional transport to measured color responses."""
from p4498_base import *
import p4498_signed as sg,p4498_aligned as ag
ROOT=BASE/'token';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='f50576f44eeff802adef466838ad426f9ad73e000857c68e8cae5d41938c9514'
METHODS=['embed','product','unsigned','down']
def prior():ag.prior();checkmod(ag,PAR)
def design():
    return plan98(__file__,'token','不先平均物名，逐词片预报 V 后能否恢复物种和花果的差异',
       '在整段上求平均可能掩盖本题读取的不同词片。保留词片分辨率应提高同属个体 V 的预报和实际换 V 的颜色效应预报。',
       '只用已有原场。按科排除拟合逐词片预测器。另给出注意力、内容和下游导数已知时的分段诊断。',
       'Post-bridge exploration; same exposures. Target per-token natural V both heads from unit '
       'features, kernel ridge .25 with intercept fit only on old card excluding entire held family. '
       'Block deletion with zero weights for excluded family, check against refit on largest omitted '
       'family. Compare signed product and down vs unsigned product, token embeddings, and prior '
       'whole-name estimates on within-genus mean V contrasts. Then D=mass*sum(prob*(V-T)), using '
       'development conditional aligned T. Predict with held-out V plus developer attention or '
       'conditional on actual attention, compare true V plus developer attention, actual natural V '
       'plus uniform weights, reversed tokens, actual V with only actual mass or only within weights. '
       'Terminal J diagnostic only for centered ten P4488 actual native response. Measure species '
       'and species-part contrasts. Require R>.10 and .05 gain lower>0 over matched controls for '
       'mean V, over token embedding, unsigned, and old direct predictor for D/color at each contrast '
       'on both forms. No full end-to-end claim with true attention or J. Family 4000 seed4475, '
       'CPU 900s disk72MiB.',
       dict(aligned=PAR,methods=METHODS),['p4498_signed.py','p4498_bridge.py','p4498_aligned.py','p4494_verify.py'])
def inputs(q):
    rows,ix,n,tok=flatnames(q);length=n.sum()//2
    f=np.repeat(fam(q).repeat(4),n[:340])
    need(len(f)==length and np.array_equal(n[:340],n[340:]),'folds')
    use=np.load(ag.seen.D/'slots.npz')['si']>=DEV//2
    y=np.concatenate([f64(np.load(ag.seen.D/f'b{l}.npz')['raw'][use]) for l in HEAD],-1)
    return n,tok,f,y
def solver(x,f):
    # Intercept KRR. Convert the deletion formula into weights on the other families only.
    n=len(f)
    x=unit0(x);K=x@x[:n].T
    M=K[:n]+.25*np.eye(n)
    inv=np.linalg.inv(M);b0=inv.sum(0)
    Z=inv-np.outer(b0,b0)/b0.sum()
    P=K[n:]@Z+b0[None,:]/b0.sum()
    W=np.zeros_like(K)
    main,ct=np.unique(f,return_counts=True);err=None
    for family in main:
        h=np.flatnonzero(f==family);t0=np.flatnonzero(f!=family)
        A=np.linalg.solve(Z[np.ix_(h,h)],-Z[np.ix_(h,t0)])
        B=P[np.ix_(h,t0)]+P[np.ix_(h,h)]@A
        W[np.ix_(h,t0)]=A
        W[np.ix_(h+n,t0)]=B
        if family==main[np.argmax(ct)]:
            l=len(t0);m=np.ones((l+1,l+1))
            m[-1,-1]=0;m[:-1,:-1]=M[np.ix_(t0,t0)]
            tar=K[np.ix_(np.r_[h,h+n],t0)]
            val=np.linalg.solve(m,np.c_[tar,np.ones(len(tar))].T).T[:,:-1]
            err=float(np.max(np.abs(val-np.vstack([A,B]))))
    need(err<1e-8 and (W[np.tile(f,2)[:,None]==f[None,:]]==0).all() and
         np.max(np.abs(W.sum(1)-1))<1e-8,'fold parity')
    return W,err
def features(tok):
    raw=np.load(fresh.D/'embeddings.npz')
    table=dict(zip(raw['keys'],f64(raw['vectors'])))
    yield 'embed',np.stack([table[k] for k in np.concatenate(tok)])
    z=f64(np.load(sg.D/'products.npy'))
    yield 'product',z
    yield 'unsigned',np.abs(z)
    del z
    yield 'down',f64(np.load(sg.D/'down.npy'))
def predict(q,log):
    n,tok,f,y=inputs(q)
    err={};saved={}
    for i,(key,x) in enumerate(features(tok)):
        W,err[key]=solver(x,f)
        saved[key]=(W@y[:len(f)]).astype('f')
        log(key,i+1,5)
    return err,saved
@threadpool_limits.wrap(limits=4)
def run(q,s):
    log=cpu_log(D)
    err,est=predict(q,log)
    np.savez(D/'token.npz',**est)
    save(D/'source.json',dict(grid=digest(q),parent=PAR,errors=err))
    log('estimated',5,5)
def paths98(q,n):
    ix=panel(q)[0]
    info=[tuple(z[DEV:] for z in packet(l,q)) for l in HEAD]
    rev=np.maximum(n[ix,None]-1-np.arange(10),0)
    row=np.arange(len(ix))[:,None]
    norm=(np.arange(10)<n[ix,None])/n[ix,None]
    def get(v,kind):
        z=np.zeros((680,10,256))
        z[np.arange(10)<n[:,None]]=v
        z=z[ix]
        if kind=='reverse':z=z[row,rev]
        out=[]
        for h,(w,pi,V,T,m,m0,Q) in enumerate(info):
            p=norm if kind=='uniform' else (pi if kind in ['dev','mass'] else w)[:,0]
            mass=(m0 if kind in ['dev','weights'] else m)[:,:1]
            a=z[:,:,128*h:128*(h+1)]
            if kind=='real':need(np.array_equal(a,V),'V lookup')
            out.append(np.einsum('nt,ntd->nd',p,a-T)*mass)
        return np.concatenate(out,1)
    return get
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    n,tok,f,y=inputs(q);obs,_,_=ag.targets(q)
    est=dict(np.load(D/'token.npz'))
    if not first:
        err,replay=predict(q,log)
        need(all(np.array_equal(v,est[k]) for k,v in replay.items()),'refit')
    J=ft.fixedJ();F=fam(q)
    preds={k:{} for k in obs}
    for key,v in est.items():preds['V'][key]=ag.pairdiff(pool98(v.astype(float),n))
    get=paths98(q,n)
    need(np.allclose(ag.splitdiff(get(y,'real')),obs['head'],atol=1e-10),'ref')
    def add(key,d):
        preds['head'][key]=ag.splitdiff(d)
        preds['color'][key]=ag.splitdiff(J(d))
    for k in ['real','dev','mass','weights','uniform','reverse']:add('true_'+k,get(y,k))
    for i,(k,v) in enumerate(est.items()):
        for rule in ['dev','own']:add(k+'_'+rule,get(v,rule))
        log(k,i+1,len(est))
    prior0=np.load(ag.D/'prediction.npz')
    out=[];z={};tab=[]
    for mode,y in obs.items():
        for name in ['product','down']:preds[mode]['pool_'+name]=prior0[mode+'_'+name].astype(float)
        for j,fr in enumerate(FRAMES):
            for metric in ['single'] if mode=='V' else ['single','interaction']:
                def take(x):return x[j] if metric=='single' else x[j,:,:,0]-x[j,:,:,1]
                tag=mode+'_'+fr+'_'+metric
                a=z[tag]={};target=take(y)
                for k,p in preds[mode].items():
                    r=a[k]=fitstat(target,take(p),np.zeros_like(target),F)
                    stem=k.split('_')[0]
                    if stem in ['product','down']:
                        tail=k[len(stem):]
                        controls=['embed'+tail,'unsigned'+tail,'pool_'+stem]
                        r['gains']={c:fitstat(target,take(p),take(preds[mode][c]),F)['gain'] for c in controls}
                        r['joint']=bool(r['R'][0]>.10 and all(u[0]>=.05 and u[1]>0 for u in r['gains'].values()))
                    out.append(dict(target=tag,arm=k,R=r['R'][0],low=r['R'][1],high=r['R'][2],win=r.get('joint')))
                for g,u in enumerate(names(q)[:340:4]):
                    tail='' if mode=='V' else '_own'
                    tab.append(dict(case=tag+'_'+str(g),family=u['family'],genus=u['genus'],zero=float(np.linalg.norm(target[g])),
                          **{k:float(np.linalg.norm(target[g]-take(preds[mode][k+tail])[g])) for k in METHODS}))
    return z,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
