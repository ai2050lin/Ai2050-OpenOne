"""Exact attended region vs competition and positional decomposition."""
from p4499_base import *
import p4499_field as cap
ROOT=BASE/'route';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='036a14b2ad49f21db65ef80dbb4b123e6b33c8252dda879c30a11196af8f4e48'
def prior():prior99();checkmod(cap,PAR)
def design():
    return plan99(__file__,'route','把部位查询与名称外竞争分开后，两头是否以不同方式选中花果',
      'B28 的总量变化更多依赖非物名位置改变，B30 的名内重排更多依赖共享部位查询。真实键控制下，预测部位选择应胜过忽略部位或反向的对照。',
      '分开末位旋转、部位后查询和竞争项。固定同一名称的 K，拿本题 Q、另一部位 Q、其他名称 Q 和跨科均值，比较真实名内权重和总量。',
      'Old exposed NP, reanalysis. Decompose log-odds part difference into symmetric Q and outside K '
      'effects by crossing actual rotated Q and non-name keys, valid mask tied to K. Name K identical. '
      'Repeat on probability mass. Dominant projection>.50 with lower>.50 and R>.10 both frames. '
      'Separate developer Q projected in position vs absolute mean, card family exclusion per part, '
      'swapped part and sibling, alias and false alias. Rotate dephased Q into recipient position, '
      'quantify lengths and exact round trip. Main R vs part development priors, raw difference vs zero '
      'secondary. Contrast flower vs fruit weights and mass. Hold real K incl outside in Q tests '
      '(diagnostic only). B30 shared query sufficient if R>.10 and gain>=.05 lower>0 vs reversed and '
      'no part, both frames. 4000 family resamples seed4475 CPU 900s disk72MiB.',
      dict(capture=PAR),['p4499_field.py'])
def run(q,s):save99(D,q,PAR)
def phase(q):
    cs=np.load(cap.D/'angles.npy').astype(float)
    need(cs.shape==(2,64,128) and np.array_equal(cs[:,:,:64],cs[:,:,64:]),'angle table')
    pos=np.array([len(v['ids'])-1 for v in q['cases']])
    def rot(x,inv=False,dest=None):
        p=(pos if len(x)==TOTAL else pos[DEV:]) if dest is None else dest
        c,s=cs[:,p]
        v=np.concatenate([-x[:,64:],x[:,:64]],1)
        return (x*c-v*s)/(c*c+s*s) if inv else x*c+v*s
    return rot
def arrays(q,l):
    sel,out,n=masks99(q);Q,K,a,b,m,_,_=cap.terms(q,l)
    r=np.arange(N);op=r^4
    valid=np.arange(10)<sel.sum(1)[:,None]
    def project(u):
        s=np.einsum('nd,ntd->nt',u,K)/128**.5
        a=logsumexp(np.where(sel,s,-np.inf),1)
        b=logsumexp(np.where(out,s,-np.inf),1)
        w=np.zeros_like(valid,float);w[valid]=np.exp((s-a[:,None])[sel])
        return dict(w=w,m=expit(a-b),odds=a-b)
    prior0,pi,V,T,M,m0,q0=packet(l,q);truth=project(Q)
    need(np.allclose(truth['w'],prior0[DEV:,0],atol=1e-9) and np.max(abs(truth['m']-m))<1e-5,'own')
    truth['m']=m
    # Same name keys and values, off-diagonal secondary changes use the non-name receiver mask.
    rot=phase(q);u=rot(q0[:,0],True)
    need(np.max(abs(rot(u)-q0[:,0]))<1e-9,'phase')
    part=np.arange(TOTAL)//4%2
    dev=lambda y:np.stack([y[:DEV][part[:DEV]==p].mean(0) for p in [0,1]])[part[DEV:]]
    f=fam(q).repeat(8)
    good=(np.tile(f,2)[:,None]!=f[None,:])&(part[DEV:,None]==part[None,DEV:DEV+680])
    mu=(good/good.sum(1,keepdims=True))@u[DEV:DEV+680]
    raw=u[DEV:]
    estimates=dict(dev=rot(dev(u)),absolute=dev(q0[:,0]),shared=rot(mu),reverse=rot(mu[op]),
           same=rot((mu+mu[op])/2),opposite=rot(raw[op]),sibling=rot(raw[r^2]),alias=rot(raw[r^1]),false=rot(raw[r^3]),
           direct=Q[op])
    preds={key:project(y) for key,y in estimates.items()}
    return truth,preds,dict(w=pi[DEV:,0],m=m0[DEV:,0])
def split(q,y,p):
    # Let f(p,r) use query from p and competitor keys from r. Contrast by query, then by keys.
    dy=minus(y);cross=minus(p)
    vals=dict(query=(dy-cross)/2,competitors=(dy+cross)/2)
    need(np.allclose(vals['query']+vals['competitors'],dy),'sum')
    return dy,vals
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    tab=[];out=[];z={};f=fam(q);n=masks99(q)[2];log=cpu_log(D) if first else lambda *a:None
    for i,l in enumerate(HEAD):
        y,p,base=arrays(q,l)
        for j,fr in enumerate(FRAMES):
            key=f'{l}_{fr}';g=z[key]={}
            g['differentLength']=int(np.count_nonzero(minus(one99(n,j))))
            for target in ['m','odds']:
                t,v=split(q,one99(y[target],j),one99(p['direct'][target],j))
                proj=g['split_'+target]={}
                for label,b in v.items():
                    r=stats99(q,t,b)['R'];a,b0=flat(t),flat(b)
                    s0=ratio((a*b0).sum(1),(a*a).sum(1),f)
                    proj[label]=dict(R=r,share=s0,dominant=bool(s0[1]>.5 and r[0]>.1))
                for a,v0 in enumerate(testrows(q)[680*j:680*(j+1)]):
                    if a%8>=4:continue
                    h=a//8*4+a%8
                    tab.append(dict(case=v0['case_id'],head=l,metric=target,delta=float(t[h]),query=float(v['query'][h]),
                             outside=float(v['competitors'][h])))
            for metric in ['m','w']:
                x=g[metric]={}
                def sub(a):return minus(one99(a[metric],j))
                d=sub(y);ref=sub(base)
                for k,pp0 in p.items():
                    val=sub(pp0)
                    primary=stats99(q,d-ref,val-ref)['R'];raw=stats99(q,d,val)['R']
                    r=x[k]=dict(R=primary,raw=raw)
                    if k in ['shared','dev','alias']:
                        controls=['reverse','same'] if k!='alias' else ['false']
                        r['gain']={c:stats99(q,d-ref,val-ref,sub(p[c])-ref)['gain'] for c in controls}
                        r['passAll']=bool(primary[0]>.1 and all(v[0]>=.05 and v[1]>0 for v in r['gain'].values()))
                    out.append(dict(head=l,frame=fr,metric=metric,arm=k,R=primary[0],low=primary[1],high=primary[2],raw=raw[0],win=r.get('passAll')))
        log('H'+str(l),i+1,2)
    return z,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
