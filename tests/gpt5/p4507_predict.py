"""Forecast the change from pinning the two heads from earlier natural observations.
Regress each species contrast on disjoint families of the original frame only.
"""
from p4507_base import *
import p4507_probe as probe
ROOT=BASE/'predict';D=ROOT/'local'
LAYERS=[19,21,22,23,25,27]
METHODS=['spelling','embedding','N19','E19','E23','E27','P27','Q','KV','mass','PN','EN','EP','read','all']
def parenthash():return file_sha(probe.D/'index.json')
def prior():prior07();check07(probe,parenthash())
def design():
    return plan07(__file__,'predict','从天然早段读数预报两头的同属差、9998 及颜色改变',
      '在不能读取 B28 及以后测试题状态时，部位和末位的天然注意力写入应比拼写、词嵌入、B27 末位残差更好地预报实际变化。',
      '每科留出，拟合只用原问法其他科。奇对称物种差核岭回归，训练按花果分开。用同一权重预报两头、单元和颜色。报告负 R 及对同属差不能解释的共同项。',
      'Exposed. Inputs both visible natural plants through B27, no test labels or later states. Trained only on card rows excluding the entire test family, fixed unit-norm difference kernel ridge .25. '
      'Primary read and all vs spelling, embedding and E27: R>.10 gain>=.05 lower>0 on single and double both frames for head changes and natural BF16 ten-color score changes separately. '
      'Unit, eleven, other methods descriptive. Family 4000 draws seed4475. CPU900s 72MiB.',
      dict(probe=parenthash(),methods=METHODS,layers=LAYERS,penalty=.25),['p4507_probe.py'])
def gram(x):
    x=unit0(x.astype(float))
    return x@x.T
def kernels(q,log):
    ix=panel(q)[0];z,L=bank98(q)
    yield 'spelling',L[np.ix_(ix,ix)]
    yield 'embedding',gram(z['embed'][ix])
    pools={k:np.zeros((N,N),float) for k in ['Q','KV','mass','PN','EN','EP']}
    for j,l in enumerate(LAYERS):
        with np.load(probe.D/f'B{l}.npz') as a:
            for k in ['name','end','part']:
                name=k[0].upper()+str(l)
                if name in METHODS:yield name,gram(f64(a[k]))
            for tag,keys in [('Q',['qE','qP']),('KV',['kN','vN','kP','vP']),('mass',['massPN','massEN','massEP']),
                             ('PN',['readPN']),('EN',['readEN']),('EP',['readEP'])]:
                for key in keys:pools[tag]+=gram(f64(a[key]))/(len(keys)*len(LAYERS))
        log('gram B'+str(l),j+1,len(LAYERS))
    for k,x in pools.items():yield k,x
    readout=(pools['PN']+pools['EN']+pools['EP'])/3
    yield 'read',readout
    yield 'all',(readout+pools['Q']+pools['KV']+pools['mass'])/4
def solve(q,K):
    # One orientation per genus x register x part x frame. Reverse signs
    # when reconstructing the full grid. All contrasts refer to the same part.
    i=np.arange(N);j=i[(i&2)==0]
    f=np.tile(fam(q).repeat(8),2)
    A=K[np.ix_(j,j)]-K[np.ix_(j^2,j)]-K[np.ix_(j,j^2)]+K[np.ix_(j^2,j^2)]
    sd=np.sqrt(np.maximum(A.diagonal(),1e-14))
    A=A/(sd[:,None]*sd[None,:])
    W=np.zeros((N,680))
    for h in np.unique(f):
        for p in [0,4]:
            train=np.flatnonzero((j<680)&(f[j]!=h)&((j&4)==p))
            test=np.flatnonzero((f[j]==h)&((j&4)==p))
            r=np.linalg.solve(A[np.ix_(train,train)]+np.eye(len(train))*.25,A[np.ix_(train,test)]).T
            W[np.ix_(j[test],j[train])]=r*.5
            W[np.ix_(j[test],j[train]^2)]=-r*.5
    W[j^2]=-W[j]
    need(not np.any(W[f[:,None]==f[:680][None,:]]) and np.array_equal(W,-W[i^2]),'family isolation')
    return W
def targets():
    y=[]
    for l in [28,30]:
        x=f64(np.load(probe.D/f'head{l}.npy'))[:,0,:128]
        y.append(x[np.arange(N)^2]-x)
    u=f64(np.load(probe.D/'unit.npy'))
    z=center(np.load(probe.D/'scores.npz')['native'])
    return np.column_stack([*y,u[:,1]-u[:,0],z[:,1]-z[:,0]])
def unpack(x):
    return dict(heads=x[:,:256],unit=x[:,256:257],ten=ten(x[:,257:]),eleven=x[:,257:])
def predict(q,log):
    y=targets();need(y.shape==(N,268),'targets')
    v={}
    for j,(k,K) in enumerate(kernels(q,log)):
        v[k]=(solve(q,K)@y[:680]).astype('f')
        log('ridge '+k,j+1,len(METHODS))
    need(list(v)==METHODS,'methods');return v
@threadpool_limits.wrap(limits=3)
def run(q,s):
    save99(D,q,parenthash())
    np.savez(D/'oof.npz',**predict(q,cpu_log(D)))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    oof=dict(np.load(D/'oof.npz'))
    if not first:
        rebuilt=predict(q,lambda *a:None)
        for k in METHODS:need(np.array_equal(oof[k],rebuilt[k]),'refit '+k)
    pred={k:unpack(x.astype(float)) for k,x in oof.items()}
    rep={};tab=[];out=[]
    for key,target in unpack(targets()).items():
        for j,fr in enumerate(FRAMES):
            for tag in ['single','double']:
                group=key+'_'+fr+'_'+tag;r=rep[group]={};t=segment(target,j,tag)
                P={k:segment(x[key],j,tag) for k,x in pred.items()}
                for k,p in P.items():
                    z=r[k]=stats99(q,t,p)
                    z['gainVs']={a:stats99(q,t,p,P[a])['gain'] for a in ['spelling','embedding','E27']}
                    z['qualified']=bool(z['R'][0]>.10 and all(v[0]>=.05 and v[1]>0 for v in z['gainVs'].values()))
                    out.append(dict(target=group,arm=k,R=z['R'][0],lower=z['R'][1],gain=z['gainVs']['E27'][0],passed=z['qualified']))
        for i,row in enumerate(testrows(q)):
            tab.append(dict(case=key+'_'+row['case_id'],name=row['noun'],family=row['family'],targetNorm=float(np.linalg.norm(target[i])),
                 **{k:float(np.linalg.norm(p[key][i]-target[i])) for k,p in pred.items()}))
    return rep,tab,out
if __name__=='__main__':launch07(ROOT,design,run,score,prior,False)
