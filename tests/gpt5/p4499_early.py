"""Forecast raw terminal query, receiving Jacobian and ten-color response with the same LOFO folds."""
from p4499_base import *
import p4499_field as cap,p4499_route as route
ROOT=BASE/'early';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='64b1a2e2d78cd1356a4deeaaa804f770dc02ec6c6817343a75f148d208deb694'
ITEMS=['prior','lex','embed','name15']+['hs'+str(l) for l in cap.LAYERS]
def prior():route.prior();checkmod(route,PAR)
def design():
    return plan99(__file__,'early','看到部位后哪一层能预报查询、末段导数和换 V 后的十色反应',
     '只用最后提问位置 hs23 应能提前估计本题末段响应，且能把冻结的 B11 预测 D 转成十色双差。',
     '不借本题真实 J，固定 P4498 的预测 D。分科拟合末位查询、完整导数及直接颜色预测，另外把预测查询放到本题真实键上作为条件诊断。',
     'Exposed 44 families 85 genera. Old card only leave out entire family; ridge .25 with intercept '
     'on normalized kernel centered then scaled per training fold for each part. Compare same predictors '
     'hs0,8,12,15,19,23,26,28,30, spelling kernel, embedding means, mean hs15 name, cross-family intercept.'
     'Primary hs23 at terminal before B23 times fixed predicted D from P4498 read. Target native actual '
     'natural minus V replacement 10 hue species contrast and species x part. Require R>.1 gain>=.05 lower>0 '
     'over prior, spelling, name15 and direct ten regression both forms both contrasts. Jacobian action on '
     'true D, later layers and attention conditional on true K diagnostic. B28 Q forecast only before 28, '
     'B30 only before 30. Centered J error vs part-intercept separately. 4000 family draws seed4475 CPU900s 72MiB.',
     dict(parent=PAR,methods=ITEMS),['p4499_field.py','p4499_route.py'])
def observations(q):
    raw=np.load(ag.factor.D/'scores.npy')
    y=ten(center(raw[:,0])-center(raw[:,ag.factor.idx('v')]))
    v=rd.compose(q,dict(np.load(rd.D/'selectors.npz')))
    J=np.load(ft.rev.D/'full.npy')[DEV:].astype(float)
    rot=route.phase(q)
    Q=np.concatenate([rot(f64(np.load(rec.D/f'head{l}.npz')['q'][DEV:,0]),True) for l in HEAD],1)
    need(J.shape==(N,11,256) and np.isfinite(J).all() and y.shape==(N,10),'target')
    return Q,J,y,v['product'],v['trueGiven']
def apply99(J,d):return ten((J@d[:,:,None])[...,0])
def kernels(q):
    ix=panel(q)[0];z,L=bank98(q)
    def kernel(x):
        a=unit0(x)
        return a@a[:680].T
    yield 'prior',None
    yield 'lex',L[np.ix_(ix,ix[:680])]
    yield 'embed',kernel(z['embed'][ix])
    yield 'name15',kernel(np.load(rec.D/'mean15.npy').reshape(-1,5120)[DEV//2:][ix].astype(float))
    for l in cap.LAYERS:
        x=f64(np.load(cap.D/f'hs{l}.npy'))
        yield 'hs'+str(l),kernel(x)
def weights(q,K):
    f=fam(q).repeat(8);part=np.arange(N)//4%2
    W=np.zeros((N,680))
    for family in np.unique(f):
        for p in [0,1]:
            a=np.flatnonzero((f!=family)&(part[:680]==p))
            h=np.flatnonzero((np.tile(f,2)==family)&(part==p))
            if K is None:
                W[np.ix_(h,a)]=1./len(a);continue
            inds=np.r_[a,h];t=len(a);C=K[np.ix_(inds,a)]
            c=C.mean(1);g=c[:t].mean()
            U=C-c[:,None]-c[:t][None,:]+g
            d=1-2*c+g
            # A constant terminal token has no within-part features.
            den=np.where(d>1.e-11,np.sqrt(np.maximum(d,0)),np.inf)
            U=U/den[:,None]/den[:t]
            mu=U[:t].mean(0)
            A=U-mu;A-=A.mean(1,keepdims=True)
            r=np.linalg.solve(A[:t]+.25*np.eye(t),A[t:].T).T
            W[np.ix_(h,a)]=r+(1-r.sum(1,keepdims=True))/t
    need(np.max(abs(W.sum(1)-1))<1e-8 and (W[np.tile(f,2)[:,None]==f[None,:]]==0).all(),'fold')
    return W
def matrices(q,log):
    Q,J,y,d,D0=observations(q);z={}
    for j,(key,K) in enumerate(kernels(q)):
        W=weights(q,K)
        def fit(y):return (W@y[:680].reshape(680,-1)).reshape(y.shape)
        a=fit(J);u=fit(Q)
        estimates=dict(q=u,pred=apply99(a,d),known=apply99(a,D0),direct=fit(y),
                       errJ=np.linalg.norm((J-a).reshape(N,-1),axis=1))
        for k,x in estimates.items():z[key+'_'+k]=x.astype(float if k!='q' else 'f')
        log(key,j+1,len(ITEMS))
    return z
@threadpool_limits.wrap(limits=4)
def run(q,s):
    save99(D,q,PAR);np.savez(D/'estimates.npz',**matrices(q,cpu_log(D)))
def physical(q,l,Q):
    sel,out,n=masks99(q)
    z=route.phase(q)(Q)
    K=f64(np.load(cap.D/f'keys{l}.npy'))
    logits=np.einsum('nd,ntd->nt',z,K)/128**.5
    a=logsumexp(np.where(sel,logits,-np.inf),axis=1)
    b=logsumexp(np.where(out,logits,-np.inf),axis=1)
    weights=np.zeros((N,10))
    weights[np.arange(10)<sel.sum(1)[:,None]]=np.exp((logits-a[:,None])[sel])
    return weights,expit(a-b)
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    z=dict(np.load(D/'estimates.npz'))
    if not first:
        check=matrices(q,log)
        need(all(np.array_equal(z[k],v) for k,v in check.items()),'refit')
    Q,J,y,d,D0=observations(q);f=fam(q);tab=[];out=[];report={}
    def scoregroup(tag,y0,preds,controls=()):
        a=report[tag]={}
        for k,p in preds.items():
            x=a[k]=stats99(q,y0,p)
            if controls and k=='hs23':
                x['gains']={c:stats99(q,y0,p,preds[c])['gain'] for c in controls}
                x['win']=bool(x['R'][0]>.10 and all(u[0]>=.05 and u[1]>0 for u in x['gains'].values()))
            out.append(dict(target=tag,method=k,R=x['R'][0],low=x['R'][1],high=x['R'][2],win=x.get('win')))
        for g,r in enumerate(names(q)[:340:4]):
            def a0(x):return float(np.linalg.norm(flat(x)[g]))
            tab.append(dict(case=tag+'_'+str(g),genus=r['genus'],family=r['family'],zero=a0(y0),
                 **{k:a0(y0-preds[k]) for k in ['hs23','prior','lex','name15']}))
    for j,fr in enumerate(FRAMES):
        for typ,op in [('species',minus_species),('double',dbl)]:
            def step(a):return op(one99(a,j))
            for k in ['pred','known','direct']:
                pred={key:step(z[key+'_'+k]) for key in ITEMS}
                controls=[]
                if k!='direct':
                    controls=['prior','lex','name15','direct23']
                    pred['direct23']=step(z['hs23_direct'])
                    pred['oracleJ']=step(apply99(J,d if k=='pred' else D0))
                tag=k+'_'+fr+'_'+typ
                scoregroup(tag,step(y),pred,controls)
                if k=='pred' and typ=='double':
                    ref=read(rd.D/'conclusion.json')['color_'+fr+'_interaction']['product']['R'][0]
                    need(abs(report[tag]['oracleJ']['R'][0]-ref)<1e-8,'frozen D')
        def err(key):return one99(z[key+'_errJ'],j)
        scoregroup('J_'+fr,err('prior'),{k:err('prior')-err(k) for k in ITEMS})
    for h,l in enumerate(HEAD):
        sl=slice(128*h,128*h+128)
        feasible=[k for k in ITEMS if not k.startswith('hs') or int(k[2:])<l]
        est={k:physical(q,l,z[k+'_q'][:,sl].astype(float)) for k in feasible}
        w,pi,_,_,m,m0,_=[x[DEV:,0] for x in packet(l,q)]
        for j,fr in enumerate(FRAMES):
            for i,(tag,obs,ref) in enumerate([('w',w,pi),('m',m,m0)]):
                def sub(y0):return minus(one99(y0-ref,j))
                scoregroup(tag+str(l)+'_'+fr,sub(obs),{k:sub(x[i]) for k,x in est.items()})
            def rel(x):return one99(x-z['prior_q'][:,sl],j)
            scoregroup('Q'+str(l)+'_'+fr,rel(Q[:,sl]),{k:rel(z[k+'_q'][:,sl]) for k in feasible})
        log('project'+str(l),h+1,2)
    return report,tab,out
def minus_species(z):
    r=z.reshape(85,2,2,2,-1)
    return r[:,:,0]-r[:,:,1]
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
