"""P4493. Held-family controls, only paired score differences and unperturbed states."""
from p4493_base import *
ROOT=BASE/'predict';D=ROOT/'local';PF=ROOT/'preflight.json'
VS=['name','add','self2','slope','active','z','x33']
def prior():prior93()
def design():
    return plan93(__file__,'predict','固定信号后预报 B34 整体与 9998 单独钳制之间的十色差异',
      '单题相同的固定 D 与天然 x34 共同预报其余单元的输出作用。',
      '旧卡按科留出，两措辞测试，中心化十色，按部位分开拟合控制。保留预测供解析导数比较。',
      'Single recipient fixed D. Contrast y(b34)-y(unit), 10 nonwhite scores recentered. '
      'Primary tensor D and natural B34 MLP input, normalized centered train kernels and ridge .25, '
      'card leave one family out, test both forms. Compare D, additive, self-squares, analogous '
      'B34 slope (no 9998), high activation, products and x33. R>.10 gain>=.05 lower>0 all controls '
      'on record, part difference and genus interaction in both modes and forms. Also predict nonname '
      'attention contribution. Exposed samples, 4000 family bootstrap seed4475. CPU 900s 72MiB.',
      dict(controls=VS))
def features(q):
    out=dict(name=fixed(q))
    for l in [33,34]:out['x'+str(l)]=f64(np.load(field.D/f'x{l}.npy')[DEV:])
    u=np.load(field.D/'unit34.npz')
    for j,k in enumerate(['slope','active']):
        ids=u['ids'][j];ix=np.searchsorted(u['ix'],ids[ids!=9998])
        g,v,z=[f64(u[key][DEV:][:,ix]) for key in 'guz']
        s=1/(1+np.exp(-g))
        out[k]=np.hstack([v*s*(1+g*(1-s)),g*s])
        if not j:out['z']=z
    return out
KEYS=['remaining','nonname']
def fit(q,log):
    t=np.hstack([prior_y(mode,k) for k in KEYS for mode in MODES])
    families=np.tile(np.repeat(fam(q),8),2)
    feats=features(q);pred={}
    for p in [0,1]:
        ids=np.where(np.arange(2*HOLD)//4%2==p)[0];n=HOLD//2
        full={k:x[ids]@x[ids[:n]].T for k,x in feats.items()}
        diag={k:(x[ids]**2).sum(1) for k,x in feats.items()}
        for h0,label in enumerate(np.unique(families)):
            a=np.where(families[ids[:n]]!=label)[0];b0=np.where(families[ids]==label)[0]
            rows=np.r_[a,b0];m=len(a);K={}
            for k,v in full.items():
                M=v[np.ix_(rows,a)];mu=M.mean(1)
                d=np.sqrt(np.maximum(diag[k][rows]-2*mu+mu[:m].mean(),1e-12))
                K[k]=(M-mu[:,None]-mu[:m][None]+mu[:m].mean())/d[:,None]/d[:m]
            A=K['name'];B=K['x34']
            models=dict(name=A,add=(A+B)/2,self2=(A+B+(A*A+B*B)/2)/3)
            models.update({k:(A+u+A*u)/3 for k,u in K.items() if k!='name'})
            y=t[ids[a]];mean=y.mean(0)
            need(max(ids[a])<680 and label not in families[ids[a]],'train')
            for k,w in models.items():
                if k not in pred:pred[k]=np.zeros_like(t)
                pred[k][ids[b0]]=mean+w[m:]@np.linalg.solve(w[:m]+np.eye(m)*.25,y-mean)
            if h0%16==0:log('fit',44*p+h0+1,88)
    return pred
def run(q,s):save(D/'source.json',dict(grid=digest(q),prior=REF93))
def sl(k,m):
    a=11*(KEYS.index(k)*2+MODES.index(m));return slice(a,a+11)
@threadpool_limits.wrap(limits=2)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *v:None
    log('start',0,88);rows=cases92(q);f=fam(q);a=fit(q,log)
    if first:np.savez(D/'fit.npz',**a)
    x=np.load(D/'fit.npz');need(all(np.allclose(x[k],v,atol=1e-8,rtol=1e-7) for k,v in a.items()),'fit')
    rep={};tab=[];summary=[]
    for k in KEYS:
        for mode in MODES:
            y=prior_y(mode,k)
            for i,name in enumerate(FRAMES):
                ix=rowslice(i);col=sl(k,mode);z=y[ix]
                r=rep.setdefault(k,{}).setdefault(mode,{}).setdefault(name,{})
                for key,u in a.items():
                    stats0=compare(z,a['x34'][ix,col],u[ix,col],f)
                    r[key]=stats0
                    summary.append(dict(target=k,mode=mode,frame=name,method=key,**{w:v['simple'][0] for w,v in stats0.items()}))
                r['passed']=all(allgood(r[key]) for key in VS)
            for j,row in enumerate(rows):
                tab.append(dict(case=row['case_id'],target=k,mode=mode,noun=row['noun'],
                   error=float(np.linalg.norm(ten(y[j]-a['x34'][j,sl(k,mode)])))))
    log('done',88,88)
    return rep,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
