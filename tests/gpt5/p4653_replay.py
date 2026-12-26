"""Recover per-direction alignment from unchanged saved update rows, no optimization."""
from p4653_learn import *
@t.no_grad()
def job():
    rr=init();p=Z/(s.tag[0]+'4')
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    w=np.load(p/'steps.npz')
    ii=[o['a']for o in read(Z/'qualification.json')['dirs']]
    rows=[rr[6*i+2]for i in ii]
    x,_,im=tensors(rows)
    tok=t.tensor(w['ids'],device=C)
    upd=t.tensor(w['updates'],device=C)
    states=cat([x,*(x+mapping(im,tok,1)@z for z in upd)])
    for k in range(8):
        s.fwd(states,k,48);s.log('replay B'+str(k),(k+1)*11)
    h=t.tensor(np.load(Z/(s.tag[0]+'1')/'h8.npy')[:-2,0],device=C)
    en=h[0::6];zh=h[2::6]
    A=(en-en.mean(0))[ii];perm=t.arange(len(ii),device=C)^1
    pool=s.pool(states,s.span(rows).repeat(3,1)).reshape(3,len(ii),-1)
    base=(pool[0]-zh[ii]).abs().max()
    measure=pool-zh.mean(0)
    def calc(dim):
        return arr(t.stack([t.nn.functional.cosine_similarity(measure,v,dim=dim)for v in [A,A[perm]]],-1))
    olderr=np.max(abs(calc(1)-w['align']))
    assert max(float(base),float(olderr))<.002,(base,olderr)
    result=calc(-1)
    assert result.shape==(3,len(ii),2) and np.isfinite(result).all()
    np.savez(s.out/'aligned.npz',align=result,old=olderr,base=float(base),pool=arr(pool))
    s.log('restored %g %g'%(base,olderr),99)
if __name__=='__main__':runjob(job)
