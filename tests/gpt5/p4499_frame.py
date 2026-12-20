"""Paired frames, balanced training pool, template shift vs readout change on other families."""
from p4499_base import *
import p4499_field as cap,p4499_route as route,p4499_early as early,p4499_chain as chain
ROOT=BASE/'frame';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='aece37677356c7044550ced0d12e88a89b1ae854d69f5cafdf3e4545fa16442a'
def prior():chain.prior();checkmod(chain,PAR)
def design():
    return plan99(__file__,'frame','跨问法失准来自末位状态平移还是读取条件改变',
     '同一批外科样本可校准 hs23 的问法平均偏移，若主要是统一偏移，跨问法预报应接近同问法。',
     '双向互换训练与评估问法。每次剔除整科，样本等量。只校正输入均值和用目标问法其他科重拟合分开报告。',
     'Post-hoc shift diagnostic. Hold chain main D frozen (original card-trained) and J downstream '
     'target, isolate receiving estimate. Same old families. Train hs23 ridge .25 within part using '
     'only other families from one wording, cross, shift input-only (center on other families of '
     'target template, labels source), change labels mean only with other families, retrain fully '
     'on target wording, also forecast direct ten scores. Validate original card-trained coefficients. '
     'Score Q(before rotation), J, logit(m) vs target-wording LOFO mean, true-D diagnostic and '
     'frozen-D color effect vs zero. Offset explanation requires improvement >=.05 lower>0 vs cross, '
     'and within .05 of retrained both directions Q,J,m and frozen-D double. No tuning; same-template '
     'training is not transfer. CPU900s disk72MiB family draws4000 seed4475.',
     dict(chain=PAR),['p4499_field.py','p4499_route.py','p4499_early.py','p4499_chain.py'])
def run(q,s):save99(D,q,PAR)
def operators(q,X):
    f=fam(q).repeat(8);part=np.arange(680)//4%2
    Y=unit0(X)
    K=Y@Y.T
    W={k:np.zeros((N,N)) for k in ['prior','cross','shift','relabel','within']}
    for family in np.unique(f):
        for p in [0,1]:
            train=np.flatnonzero((part==p)&(f!=family))
            test=np.flatnonzero((part==p)&(f==family))
            n=len(train)
            for off in (0,680):
                h=test+off;a=train+off;b=train+680-off
                W['prior'][np.ix_(h,a)]=1./n
                for key,src,center0 in [('cross',b,b),('shift',b,a),('within',a,a)]:
                    A=K[np.ix_(src,src)]
                    B=K[np.ix_(h,src)]
                    C=K[np.ix_(center0,src)]
                    c=A.mean(0)
                    U=A-c-c[:,None]+c.mean()
                    V=B-B.mean(1,keepdims=True)-C.mean(0)+C.mean()
                    r=np.sqrt(np.maximum(1-2*c+c.mean(),1e-11))
                    rh=np.sqrt(np.maximum(1-2*K[np.ix_(h,center0)].mean(1)+K[np.ix_(center0,center0)].mean(),1e-11))
                    U/=r[:,None]*r;V/=rh[:,None]*r
                    mu=U.mean(0)
                    U=U-mu-mu[:,None]+mu.mean()
                    V=V-mu-V.mean(1,keepdims=True)+mu.mean()
                    m=np.linalg.solve(U+.25*np.eye(n),V.T).T
                    m+=(1-m.sum(1,keepdims=True))/n
                    W[key][np.ix_(h,src)]=m
                    if key=='shift':
                        W['relabel'][np.ix_(h,src)]=m-1./n
                        W['relabel'][np.ix_(h,a)]=1./n
    ff=np.tile(f,2);dev=early.weights(q,K[:,:680])
    need(np.allclose(dev,np.vstack((W['within'][:680,:680],W['cross'][680:,:680])),atol=1e-8),'coeff parity')
    need(all(np.allclose(m.sum(1),1) and (m[ff[:,None]==ff[None,:]]==0).all() for m in W.values()),'holdout')
    return W
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    w=operators(q,f64(np.load(cap.D/'hs23.npy')))
    Q,J,y,_,actual=early.observations(q)
    _,obs=chain.assemble(q,dict(np.load(chain.D/'keys.npz')))
    fix=obs['head'][1]['main']
    m=np.stack([logit(np.load(rec.D/f'head{l}.npz')['mass'][DEV:,0].astype(float)) for l in HEAD],1)
    fit=lambda t,k:(w[k]@t.reshape(N,-1)).reshape(t.shape)
    vec={}
    for i,k in enumerate(w):
        j=fit(J,k)
        vec[k]=dict(Q=fit(Q,k),J=j,mass=fit(m,k),direct=fit(y,k),
             pred=early.apply99(j,fix),given=early.apply99(j,actual))
        log(k,i+1,len(w))
    report={};tab=[];out=[]
    for j,fr in enumerate(FRAMES):
        for label,x in [('Q',Q),('J',J),('mass',m),('direct',y),('pred',y),('given',y)]:
            def take(t):
                return one99((t-vec['prior'][label]) if label in ['Q','J','mass'] else t,j)
            def tr(t):
                r=take(t)
                return dbl(r) if label in ['pred','given','direct'] else r
            target=tr(x)
            pred={k:tr(v[label]) for k,v in vec.items()}
            tag=label+'_'+fr;group=report[tag]={}
            for k,v in pred.items():
                a=group[k]=stats99(q,target,v,pred['cross'])
                a['vsWithin']=stats99(q,target,v,pred['within'])['gain']
                a['close']=bool(a['gain'][0]>=.05 and a['gain'][1]>0 and abs(a['vsWithin'][0])<=.05)
                out.append(dict(target=tag,arm=k,R=a['R'][0],low=a['R'][1],high=a['R'][2],gain=a['gain'][0],gap=a['vsWithin'][0],close=a['close']))
            if label=='pred':
                ref=read(chain.D/'conclusion.json')['color_'+fr+'_double']['main']['R'][0]
                need(abs(ref-group['within' if not j else 'cross']['R'][0])<1.e-7,'chain replay')
            for g,u in enumerate(names(q)[:340:4]):
                def norm(z):return float(np.linalg.norm(flat(z)[g]))
                tab.append(dict(case=tag+'_'+str(g),family=u['family'],genus=u['genus'],zero=norm(target),
                     **{k:norm(target-v) for k,v in pred.items()}))
    return report,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
