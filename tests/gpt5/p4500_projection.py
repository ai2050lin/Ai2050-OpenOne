"""Compare a frozen native row plus other-family residual with pure kernel regression."""
from p4500_base import *
import p4500_capture as ac
ROOT=BASE/'projection';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='d7acf5d62949500f8d0e8649adbc0562e281cea1e4d073d4db2e055200805ee9'
def prior():prior00();checkmod(ac,PAR)
def design():
    return plan00(__file__,'projection','把原生投影行与跨科预测分开，检验名称里的花果信息能走到哪一步',
     '保留名称早期全坐标，用后层原生行预报读入值，再只学其他科上漏掉的部分，可提高两个头传入和实测十色双差预测。',
     '用同一残差比较直接、核回归、留原生行拟合残差三法。沿用 P4499 末位 hs23 估计总量和接收端，剥离 K、Q 与 V 的变更。',
     'Exposed. Old card leave family out KRR .25. Direct rows at name and terminal hs23, target '
     'RMS before projections and after Q/K, restore original angles. Residual correction uses '
     'the same kernel weights as fitting the whole target. Keep predicted mass and J. Primary '
     'res23 vs P4499, pure23 and direct23 on D and native ten. R>.10 gain>=.05 lower>0 each, '
     'both frames, species and double. Known J diagnostic, alternate depths and isolated swaps '
     'exploratory. Family 4000 seed4475. CPU900s 72MiB.',
     dict(capture=PAR),['p4500_ledger.py','p4500_capture.py'])
def predict(q,log):
    n,_,f,y=tk.inputs(q);ix=panel(q)[0];rot=chain.route.phase(q)
    ok=np.arange(10)<n[:,None];pos=np.concatenate([v['spans']['N'] for v in names(q)])
    info=dict(np.load(chain.D/'keys.npz'))
    U=early.observations(q)[0]
    V=np.load(tk.D/'token.npz')['product'].astype(float)
    Q=np.load(early.D/'estimates.npz')['hs23_q'].astype(float)
    K=info['product'].astype(float)
    keep=np.arange(N)%8<4
    key=np.concatenate([rot(f64(np.load(rec.D/f'head{l}.npz')['k'][DEV:][keep][ok]),True,pos) for l in HEAD],1)
    T=[packet(l,q)[3][DEV:] for l in HEAD]
    def state(v,k,u):
        def pad(z):
            a=np.zeros((680,10,128));a[ok]=z
            return a[ix]
        parts=[]
        for h,l in enumerate(HEAD):
            sl=slice(h*128,(h+1)*128)
            w=np.einsum('nd,ntd->nt',rot(u[:,sl]),pad(rot(k[:,sl],False,pos)))/128**.5
            w=np.where(ok[ix],w,-np.inf)
            p=np.exp(w-logsumexp(w,1,keepdims=True))
            m=expit(info['scalar'][:,h,0])
            parts.append(np.einsum('ij,ijk->ik',m[:,None]*p,pad(v[:,sl])-T[h]))
        return np.concatenate(parts,1)
    pred=dict(B11=state(V,K,Q))
    for i,a in enumerate(ac.LAYERS):
        x=f64(np.load(ac.D/f'n{a}.npy'));t=f64(np.load(cap.D/f'hs{a}.npy'))
        M,_=tk.solver(x,f);z=unit0(t);W=early.weights(q,z@z[:680].T)
        def values(kind,target,A,z):
            native=np.concatenate([ac.direct(z,l,kind) for l in HEAD],1)
            plain=A@target[:A.shape[1]]
            return plain,native,native+A@(target-native)[:A.shape[1]]
        v,v0,v1=values('V',y,M,x);k,k0,k1=values('K',key,M,x);u,u0,u1=values('Q',U,W,t)
        pred['pure'+str(a)]=state(v,k,u)
        pred['direct'+str(a)]=state(v0,k0,u0)
        pred['res'+str(a)]=state(v1,k1,u1)
        if a==23:
            need(np.allclose(u,Q,atol=3e-6),'same terminal')
            pred.update(changeV=state(v1,K,Q),changeK=state(V,k1,Q),changeQ=state(V,K,u1),
                        changeVK=state(v1,k1,Q),plainV=state(v,K,Q))
        log('depth'+str(a),i+1,4)
    return pred
@threadpool_limits.wrap(limits=4)
def run(q,s):
    save99(D,q,PAR)
    np.savez(D/'forecast.npz',**predict(q,cpu_log(D)))
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    J,H,d,g,y,*_=raw00(q);states=dict(np.load(D/'forecast.npz'))
    need(np.allclose(states['B11'],g,atol=1.e-8),'baseline')
    rep={};tab=[];out=[]
    for i,(kind,target,A) in enumerate([('head',d,None),('color',y,H),('givenJ',y,J)]):
        pp={k:v if A is None else act(A,v) for k,v in states.items()}
        for k,fn in metrics00():
            tag=kind+'_'+k;r=rep[tag]={}
            t=fn(target);p={k:fn(v) for k,v in pp.items()}
            for name,a in p.items():
                rr=r[name]=stats99(q,t,a,p['B11'])
                if name=='res23':
                    rr['controls']={c:stats99(q,t,a,p[c])['gain'] for c in ['pure23','direct23']}
                    rr['all']=bool(rr['passed'] and all(x[0]>=.05 and x[1]>0 for x in rr['controls'].values()))
                out.append(dict(target=tag,method=name,R=rr['R'][0],gain=rr['gain'][0],low=rr['gain'][1],high=rr['gain'][2]))
            tab.extend(rows00(q,tag,t,p,list(p)))
        log(kind,i+1,3)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
