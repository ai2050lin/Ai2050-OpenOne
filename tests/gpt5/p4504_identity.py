"""Can the identity transfer be recovered by balancing the two remaining inputs?"""
from p4504_base import *
import p4504_routes as rt,p4504_engine as en
ROOT=BASE/'identity';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='763b9904f10c6dce88ba1f8f2ea63340c3fe5d4cfc7f1e8fb1f9b1207ec82ae9'
def prior():prior04();checkmod(rt,PAR)
def design():
    return plan04(__file__,'identity','均衡每一个接收背景后，同属同色的两种花能否用另一名称配回',
        '若跨名差仅由接收背景造成，把其余两个输入各四名完全均衡后，正确异名仍应互为最近。',
        '对每个固定来源平均其余两因子的全部十六格。用学名与俗名的花果响应比较同属双向严格互选、物种差向量恢复和错配增益。另列早期末位、头对、未均衡和 9998 单元。',
        'Exposed follow-up of failed alias contrast. No supervised fit. Compare register transfer on difference '
        'of B25 response between species and double. Both raw concatenated parts and flower minus fruit. '
        'For C require R>.5 signed lower>.50 gain>=.10 lower>0 vs wrong, strict 4/4 mutual matching >=50% '
        'over all and stable21, in both frames, ten and eleven and precisions. Ties fail. Also report '
        'E, P, original diagonal and single B34 activation for comparison. 4000 family draws seed4475. CPU900s 72MiB.',
        dict(parent=PAR),['p4504_'+k+'.py' for k in ['engine','routes','risk']])
def run(q,s):save99(D,q,PAR)
def factorial(v):
    z=v.reshape(2,85,2,4,4,4,-1);c,e,p=np.indices((4,4,4))
    x=z[:,:,:,c,e^c,p^c]
    need(x.shape==z.shape,'balanced grid')
    yield 'raw',z[:,:,:,:,0,0]
    for k,name in enumerate('CEP'):
        yield name,x.mean(axis=tuple(i for i in [3,4,5] if i!=k+3))
def sources():
    for name,v,*_ in en.blocks04(np.load(rt.D/'scores.npz')):yield name,v
    z=f64(np.load(rt.D/'unit.npy'))
    yield 'U9998',(z[:,::2]-z[:,1::2])[:,:,None]
def distances(m):
    a,b=m[:,::2],m[:,1::2]
    d=np.sum((a[:,:,None,:]-b[:,None,:,:])**2,axis=-1)
    worst=np.maximum(d[:,0,0],d[:,1,1]);other=np.minimum(d[:,0,1],d[:,1,0])
    return d,(other>worst),a[:,0]-a[:,1],b[:,0]-b[:,1]
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    ok=jt.rowsets(q);rep={};out=[];tab=[]
    for label,v in sources():
        for src0,x in factorial(v):
            for j,fr in enumerate(FRAMES):
                for tag,dat in [('species',x[j].transpose(0,2,1,3)),('double',x[j,:,0]-x[j,:,1])]:
                    key='_'.join([label,fr,tag])
                    d,b,a,y=distances(dat.reshape(85,4,-1))
                    r=fit01(q,np.stack([a,y],1),np.stack([y,a],1),-np.stack([y,a],1))
                    r.update(full=int(b.sum()),known=int(b[ok].sum()),qualified=bool(passed03(r) and b.sum()>=43 and b[ok].sum()>=11))
                    rep.setdefault(key,{})[src0]=r
                    out.append(dict(target=key,arm=src0,R=r['R'][0],gain=r['gain'][0],full=r['full'],known=r['known'],passed=r['qualified']))
                    for i in range(85):
                        tab.append(dict(case=key+'_'+src0+'_'+str(i),genus=testrows(q)[i*8]['genus'],known=bool(ok[i]),
                            matched=bool(b[i]),aa=float(d[i,0,0]),ab=float(d[i,0,1]),ba=float(d[i,1,0]),bb=float(d[i,1,1])))
    if first:cpu_log(D)('complete',1,1)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
