"""Regress effects on directions actually used, including matched substitutions in training only."""
from p4500_base import *
import p4500_projection as pj,p4500_alias as al
from scipy.linalg import solve
ROOT=BASE/'reachable';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='19c3eb65e4763b5e38f3a1298edbb4bc594121f8dfc69fe7f157a9c060a97205'
SUB='646083cbbb79be2ed394a67be8ad2e149d2da4adc20ccc05a1f659ae08c2ed4b'
def prior():prior00();checkmod(pj,PAR);checkmod(al,SUB)
def design():
    return plan00(__file__,'reachable','直接拟合实际读入方向上的十色效应，能否替代完整的末段导数预测',
    '用其他科实际走过的方向和对应十色效应，在看完问题的 hs23 上拟合局部响应，可以提高花果双差预报。',
    '固定传入预报 res23。开发集分部位平均导数作起点，联合核拟合其他科原量、真异名与同属假异名方向的实测响应残差。',
    'Exposed data. By part train on old card only excluding family, ridge .25 on kernel '
    '(1+dot(normalized centered terminal states))*dot(unit D directions). Normalize outcomes per '
    'dose. Use original plus two matched directions, compare original only, J action pseudo-labels, '
    'fixed J0, full learned J, direct ten response regression. Test D estimated only, actual D diagnostic. '
    'Primary native-trained triple R>.10 gain>=.05 lower>0 vs learned J, J0 and direct on both '
    'species and double in both frames and both precisions. CPU900s 72MiB, 4000 draws seed4475.',
    dict(projection=PAR,alias=SUB),['p4500_ledger.py','p4500_capture.py','p4500_projection.py','p4500_alias.py'])
def fit(q,log):
    J,H,d,g,y,fp,_=raw00(q)
    a=np.load(pj.D/'forecast.npz')['res23']
    dev=j10(np.load(ft.rev.D/'full.npy')[:DEV].astype(float))
    part=np.arange(N)//4%2
    J0=np.stack([dev[part[:DEV]==p].mean(0) for p in [0,1]])[part]
    x=unit0(f64(np.load(cap.D/'hs23.npy')))
    donors=matched.donors(q)[:,[0,2]]
    train=np.stack([d,d+al.delta(d,donors[:,0]),d+al.delta(d,donors[:,1])],1)
    pred=dict(full=act(H,a),mean=act(J0,a),direct=np.load(early.D/'estimates.npz')['hs23_direct'],
              lateD=act(H,d),lateJ=act(J,a))
    def labels(v,mode):
        return np.concatenate([v[:,None],v[:,None]+al.truth(mode)],1)
    truth=np.concatenate([labels(y,'native'),labels(fp,'tail32'),train@J.transpose(0,2,1)],-1)
    zero=train@J0.transpose(0,2,1)
    resp=(truth-np.tile(zero,(1,1,3)))/np.linalg.norm(train,axis=2,keepdims=True)
    used=np.zeros(N)
    for i,(tr,te) in enumerate(folds00(q)):
        need(not set(fam(q)[tr//8])&set(fam(q)[te%680//8]),'held family')
        for p in [0,1]:
            b0=tr[part[tr]==p];t=te[part[te]==p];used[t]+=1
            mu=x[b0].mean(0)
            L=unit0(x[b0]-mu);R=unit0(x[t]-mu)
            K=1+L@L.T;C=1+R@L.T
            for count,tag in [(1,'single'),(3,'triple')]:
                u=unit0(train[b0,:count].reshape(-1,256))
                Y=resp[b0,:count].reshape(-1,30)
                A=K.repeat(count,0).repeat(count,1)*(u@u.T)
                A.flat[::len(A)+1]+=.25
                beta=solve(A,Y,assume_a='pos')
                for name,vec in [('',a),('Given',d)]:
                    cross=C.repeat(count,1)*(vec[t]@u.T)
                    result=cross@beta
                    for suffix,r in zip(['','Tail','Slope'],np.split(result,3,axis=1)):
                        pred.setdefault(tag+name+suffix,np.zeros_like(y))[t]=act(J0[t],vec[t])+r
        if i%8==0 or i==43:log('families',i+1,44)
    need((used==1).all(),'coverage')
    return pred
@threadpool_limits.wrap(limits=3)
def run(q,s):
    save99(D,q,PAR);np.savez(D/'forecast.npz',**fit(q,cpu_log(D)))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    _,_,_,_,y,fp,_=raw00(q)
    pred=dict(np.load(D/'forecast.npz'));rep={};tab=[];out=[]
    for i,(m,v) in enumerate([('native',y),('tail32',fp)]):
        for k,fn in metrics00():
            target=fn(v);p={key:fn(x) for key,x in pred.items()}
            tag=m+'_'+k;r=rep[tag]={}
            for key,x in p.items():
                rr=r[key]=stats99(q,target,x,p['full'])
                if key=='triple':
                    rr['controls']={k:stats99(q,target,x,p[k])['gain'] for k in ['mean','direct']}
                    rr['all']=bool(rr['passed'] and all(v[0]>=.05 and v[1]>0 for v in rr['controls'].values()))
                out.append(dict(target=tag,method=key,R=rr['R'][0],gain=rr['gain'][0],lo=rr['gain'][1],hi=rr['gain'][2]))
            tab.extend(rows00(q,tag,target,p,list(p)))
        log(m,i+1,2)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
