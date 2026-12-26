from p4616_stats import *
import csv,sys,itertools
from math import factorial
roles=['common','form','plant','question']
rr=read(Z/'rows.json')
raw,g,n,ok=base()
def strata():
    same=[];clear=[]
    for i in test:
        a,b=orig['pairs'][i]['ab']
        l,c=a['token'];m,d=b['token']
        for j,seq in enumerate([l,m,c,d]):
            z=rr[14*i+2+j]
            assert z['ids'][z['start']:z['end']]==seq
        same.append(len(l)==len(m) and len(c)==len(d))
        clear.append(not set(l+m).intersection(c+d))
    return dict(all=np.ones(len(test),bool),passed=ok[test],nonwhite=g[test]!=9,matched=np.array(same)&clear,equal=np.array(same),disjoint=np.array(clear))
def exposure():
    # P4615 linear attribution on its own old held-out 20 pairs. Different question boundary from M.
    t=np.load(T/'trace1/trace.npz');parts=read(Z/'parts.json')
    table=[];groups=[]
    for j in range(8,14):
        b=parts[str(j)]
        indices=np.array(b['groups']).flatten()
        assert len(set(indices))==128 and sorted(indices)==sorted(read(T/'groups.json')[str(j)]['candidate'])
        a=t[str(j)].astype(float)
        x=(a[:,0,indices]/a[:,1].sum(1,keepdims=True)).reshape(2,32,2,2,128)
        y=np.stack([x.mean((0,2,3)),np.diff(x.mean((0,3)),axis=1)[:,0]/2,np.diff(x.mean((0,2)),axis=1)[:,0]/2,np.diff(x.mean((2,3)),axis=0)[0]/2])
        power=(x*x).mean((0,2,3))
        groups.append([])
        for sl in [slice(12),slice(12,None)]:
            f=(y[:,sl]**2).mean(1)/power[sl].mean(0)
            groups[-1].append(np.vstack([f,1-f.sum(0)]))
        train,hold=groups[-1]
        assert np.allclose(train[:4],np.array(b['share'])[:,np.array(b['order']).flatten()])
        for u,k in enumerate(indices):table.append([j,k,roles[u//32],*train[:,u],*hold[:,u]])
    with open(Z/'units.csv','w',newline='',encoding='utf-8-sig')as h:
        w=csv.writer(h);w.writerow(['block','unit','assignment']+[q+'_'+p for q in ['discovery','hold']for p in roles+['remainder']]);w.writerows(table)
    report=np.array(groups).reshape(6,2,5,4,32).mean((0,4)).transpose(0,2,1)
    write(Z/'attribution.json',dict(rows=roles,cols=roles+['remainder'],discovery=report[0].tolist(),hold=report[1].tolist()))
    print(report.round(4))
def decomp(v):
    # v: arms, pair, question index (8 positions), color
    x=v.reshape(len(v),len(test),2,2,2,11)
    m=x.mean((2,3,4))
    components=[m]+[np.diff(x.mean(tuple(k for k in [2,3,4] if k!=a)),axis=2)[:,:,0]/2 for a in (3,4,2)]
    e=np.stack([sq(u) for u in components],-1)
    rem=sq(v).mean(-1)-e.sum(-1)
    assert rem.min()>-1e-10
    return np.concatenate([e,rem[...,None]],-1)
def evaluate(kind):
    d=valid(kind+'1');plan=read(d/'design.json')
    y=np.load(d/'scores.npy').astype(float);v=center(y-y[:1])
    assert np.isfinite(v).all() and abs(y[0]-raw[test,2:2+y.shape[2]]).max()<.002
    assert plan['ids']==[int(14*i+j)for i in test for j in range(2,y.shape[2]+2)]
    f=v[:,:,:8];loss=sq(f);energy=decomp(f);flips=(y.argmax(-1)!=y[:1].argmax(-1))
    out={'check':read(d/'check.json'),'design':plan.get('arms',plan.get('bits'))}
    if kind=='late':
        sh=np.zeros((4,len(test)))
        for r in range(4):
            for a in range(16):
                if a&(1<<r):continue
                q=a.bit_count()
                sh[r]+=(loss[a+(1<<r)]-loss[a]).mean(-1)*factorial(q)*factorial(3-q)/24
        assert np.allclose(sh.sum(0),loss[15].mean(-1))
        np.save(Z/'contribution.npy',sh.T)
    for name,mask in strata().items():
        idx=test[mask]
        def stats(x,alpha=.05):return ci(x[mask],idx,alpha)
        def tab(x):return summary(x[:,mask].swapaxes(0,1),idx)
        avgLoss=loss.mean(-1)
        q=out[name]=dict(n=len(idx),nf=len(np.unique(families[idx])),mse=tab(avgLoss),parts=tab(energy),flip=flips[:,mask,:8].sum((1,2)).tolist(),answers=(y[:,mask,:8].argmax(-1)==g[idx,None]).sum((1,2)).tolist())
        if kind=='roles':
            e=energy[6:10,:,:4]
            delta=np.stack([e[j,:,j]-np.delete(e[:,:,j],j,0).mean(0)for j in range(4)],-1)
            q.update(adv=stats(delta,.0125),leaf=tab(sq(v[:,:,8:]).mean(-1)),leafFlip=flips[:,mask,8:].sum((1,2)).tolist(),
                     keepGain=stats((avgLoss[1]-avgLoss[10:12]).T))
        elif kind=='transfer':
            for label,ix in [('both',np.arange(8)),('latin',[0,1,4,5]),('common',[2,3,6,7])]:
                z=loss[:,:,ix].mean(-1)
                q[label]=dict(mse=tab(z),**{k:stats(z[a]-z[b]) for k,a,b in [
                ('true',5,4),('vsOff',1,4),('vsAvg',6,4),('order',7,4),('sameVsWrong',3,2),
                ('centered',10,9),('plusGain',8,9)]})
        elif kind=='late':
            q.update(shapley=stats(sh.T),reReadMinusInherited=stats(avgLoss[14]-avgLoss[1]),
                     interactionEnergy=stats(sq(f[15]-f[14]-f[1]).mean(-1)),
                     lossInteraction=stats(avgLoss[15]-avgLoss[14]-avgLoss[1]),
                     rescue=stats((avgLoss[15]-avgLoss[[14,13,11,7]]).T),
                     pairInteraction=stats(np.stack([sq(f[a+b]-f[a]-f[b]).mean(-1)for a,b in itertools.combinations([1,2,4,8],2)],1)))
    write(Z/(kind+'.json'),out)
    for k in ['all','passed']:print(k,{n:np.round(m,6).tolist() for n,m in out[k].items() if n in ['mse','flip','adv','leaf','shapley','reReadMinusInherited','interactionEnergy','rescue']})
    if kind=='transfer':
        for k in ['all','passed','matched','nonwhite']:
            print(k,[(z,out[k][z]['true'],out[k][z]['vsOff'],out[k][z]['vsAvg']) for z in ['both','latin','common']])
if __name__=='__main__':
    check_write(Z,1<<26)
    if sys.argv[1]=='exposure':exposure()
    else:evaluate(sys.argv[1])
