from p4622_base import *
@t.no_grad()
def run():
    lock=read(U/'cross-lock.json')
    for f,h0 in lock['files'].items():assert sha(U/f)==h0
    assert lock['time']<read(s.out/'plan.json')['start']
    f=np.load(valid('predict1')/'pred.npz');W=f['w']
    q=read(U/'cross.json');rr=q['rows'];ids=np.array(q['indices'])
    X,D,h=source5();del h
    x,last=engine.inputs([r['ids']for r in rr]+[[0]*28]);x=x[:-1];last=last[:-1]
    assert s.W==28
    for j in range(19):
        s.fwd(x,j,36)
        if j%3==0:s.log('q12 B%d'%j,1+j)
    T,h=tap(x)
    output=t.empty((2,51,2,24,s.W,s.H),device='cpu')
    norms=[]
    for m,z,r in np.ndindex(2,51,2):
        a=weight(W[m,z,r],X,D)
        norms.append(float(a.double().norm()))
        output[m,z,r].copy_(h[ids[z]]+F.linear(T[ids[z]],a))
        if z%10==0 and r==0:s.log('linear '+str(z),20+5*m+z//10)
    del T,X,D,a
    t.cuda.empty_cache()
    assert abs(np.reshape(norms,(2,51,2))-f['nn']).max()<.002
    o=output.flatten(0,3).cuda();del output
    u=t.cat([o,h]);del o,h
    fwd(u,False,31,3.35)
    ends=t.cat([last[ids].repeat_interleave(2,0).flatten().repeat(2),last])
    a=s.score(u,ends).cpu().numpy();assert np.isfinite(a).all()
    np.savez(s.out/'cross.npz',score=a[:-812].reshape(2,51,2,24,13),base=a[-812:],ids=ids)
if __name__=='__main__':start(run)
