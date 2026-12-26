from p4622_base import *
@t.no_grad()
def run():
    d=valid('predict1')
    assert read(d/'plan.json')['start']<read(s.out/'plan.json')['start']
    f=np.load(d/'pred.npz');W=f['w'];ids=np.stack([np.r_[z*12+np.arange(12),row]for z,row in enumerate(f['q'])])
    X,D,h=source5();del h
    rr=read(U/'rows.json')+read(C/'q10.json')
    x,last=engine.inputs([r['ids']for r in rr]+[[0]*28]);x=x[:-1];last=last[:-1]
    assert s.W==28
    for j in range(19):
        s.fwd(x,j,36)
        if j%2==0:s.log('q11 B%d'%j,1+j)
    T,h=tap(x)
    output=t.empty((51,2,84,s.W,s.H),device='cpu');order=[]
    nn=[]
    for z in range(51):
        local=ids[z,:12];ii=np.r_[ids[z],612+local]
        order.extend([np.r_[ids[z],ii]]*2)
        for r in range(2):
            for m,sl,pos in [(0,slice(36),slice(36)),(1,slice(48),slice(36,84))]:
                a=weight(W[m,z,r],X,D)
                nn.append(float(a.double().norm()))
                output[z,r,pos].copy_(h[ii[sl]]+F.linear(T[ii[sl]],a))
        if z%4==0:s.log('linear '+str(z),20+z//5)
    del T,X,D,a
    t.cuda.empty_cache()
    n=np.array(nn).reshape(51,2,2).transpose(2,0,1)
    assert abs(n-f['nn']).max()<.002
    o=output.flatten(0,2).cuda();del output
    for j in range(20,40):
        with s.layers(j)as ls:
            for v in (o,h):
                for u in v.split(36):u.copy_(s.block(ls[0],u))
        del ls
        s.log('verify B%d'%j,30+int((j-19)*3.4))
    b=s.score(h,last).cpu().numpy()
    out=s.score(o,last[np.array(order).flatten()]).view(51,2,84,13).cpu().numpy()
    err=float(abs(b[612:]-np.load(C/'verify1/q10.npz')['base']).max())
    print('base error',err);assert err<.002 and np.isfinite(out).all()
    np.savez(s.out/'test.npz',base=b,score=out,n=n,ids=ids)
    write(s.out/'audit.json',dict(error=err,forecast=sha(d/'pred.npz')))
if __name__=='__main__':start(run)
