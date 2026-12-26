from p4617_freeze import *
def data(tag):
    p=J/tag
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    a=read(p/'plan.json')
    assert a['lock']==sha(J/'lock.json') and a['start']>read(J/'lock.json')['time']
    return p
def strata17():
    equal=[]
    for p in orig['pairs']:
        a,b=[r['token']for r in p['ab']]
        equal.append(all(len(q)==len(r)for q,r in zip(a,b))and not set(a[0]+b[0])&set(a[1]+b[1]))
    return {'all':np.arange(101),'hold':test,'pass':test[ok[test]],'passAll':np.flatnonzero(ok),'match':test[np.array(equal)[test]]}
def pair(v):
    return (v[:,0::2]-v[:,1::2])/2
def rms(v,idx):
    return np.sqrt(np.array(summary(v[idx]**2,idx))).tolist()
def delta(e1,e2,idx):
    v=avg(np.stack((e1[idx]**2,e2[idx]**2),-1),idx)
    def sub(z):
        e=np.sqrt(z)
        return e[...,0]-e[...,1]
    return np.stack([sub(v.mean(0)),*np.quantile(sub(v[boot(len(v))].mean(1)),[.025,.975],axis=0)],axis=-1).tolist()
def run():
    check_write(J,1<<24);p=data('capture2')
    kk=np.load(p/'kernel.npy')
    assert np.linalg.eigvalsh(kk).min()>-1e-5
    y=targets(kk,[0,1],[4,5,6,7])
    f=np.load(J/'predictions.npz');pred=f['terms']
    def calc(u):return np.stack([*pair(u).transpose(2,0,1)[:2],pair(np.exp(u[...,0]+u[...,2])*u[...,1]),pair(u[...,3])],-1)
    z=calc(y);assert np.allclose(z[:,:,2],z[:,:,3])
    h=np.stack([calc(x) for x in pred])
    errs=h-z
    report={'correct':int(correct.sum()),'testCorrect':int(correct[test].sum()),'q4':int(correct[test,4:].sum())}
    for s,idx in strata17().items():
        report[s]=dict(n=len(idx),nf=len(set(families[idx])),methods=f['methods'].tolist(),rms=[rms(u,idx)for u in errs],vsZero=delta(errs[0],errs[-1],idx),vsLex=delta(errs[2],errs[-1],idx),
                     absLevel=[rms(u[:,:,:2]-y[:,:,:2],idx) for u in pred],sign=summary((h[-1,idx]*z[idx]>0).astype(float),idx))
    write(J/'gradient.json',report)
    np.savez(J/'gradient.npz',terms=y,observed=z,predicted=h)
    print(report['testCorrect'],report['q4'],report['pass']['n'],report['pass']['nf'])
    for s in ['hold','pass','all']:print(s,np.round([report[s]['rms'][j]for j in [0,2,4]],5))
base17=np.load(J/'capture2/base.npy')
g=np.array([p['gold']for p in orig['pairs']]);new=np.array([p['new']for p in orig['pairs']])
correct=base17.argmax(-1)==g[:,None];ok=correct.all(1)
if __name__=='__main__':run()
