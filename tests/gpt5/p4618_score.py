from p4617_metrics import *
from p4618_freeze import tm,L
def verified18(tag):
    d=L/tag
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    plan=read(d/'plan.json')
    assert plan['lock']==sha(L/'lock.json')and plan['start']>read(L/'lock.json')['time']
    return d
cap=verified18('capture1')
base=np.load(cap/'scores.npy').astype(float)
kernel=np.load(cap/'cross.npy')
pred=np.load(L/'prediction.npz')
q5=base[:404,:11].reshape(101,4,11)
good=(q5.argmax(-1)==g[:,None]).all(1)&correct[:,:4].all(1)
strata={'all':np.arange(101),'hold':test,'pass':test[good[test]],'match':strata17()['match']}
def metrics():
    check_write(L,1<<24)
    obs=tm(kernel)
    assert np.array_equal(pred['fold'],families%4)
    pp=pred['tm'];err=pp-obs
    def flag(x):return x[...,0]>abs(x[...,1])
    result={}
    for k,idx in strata.items():
        true=flag(obs[idx]);hit=flag(pp[:,idx])
        z=result[k]=dict(n=len(idx),nf=len(set(families[idx])),gold=true.sum(0).tolist(),pred=hit.sum(1).tolist(),tp=(hit&true).sum(1).tolist(),
           zero=rms(obs,idx),rms=[rms(x,idx)for x in err],sign=summary((pp[-1,idx]*obs[idx]>0).astype(float),idx),
           vsZero=delta(obs,err[-1],idx),vsLex=delta(err[1],err[-1],idx),vsEmb=delta(err[2],err[-1],idx),
           vsHs8=delta(err[3],err[-1],idx),oracle=rms(tm(np.load(J/'capture2/kernel.npy')[:,:4,4:])-obs,idx))
        if k=='hold':
            print(z['zero'],np.round(z['rms'],4));print(z['gold'],z['pred'],z['tp'],np.round(z['vsZero'],5))
    print('pass',result['pass']['n'],result['pass']['nf'])
    write(L/'tm.json',result)
    np.save(L/'tm.npy',obs)
if __name__=='__main__':metrics()
