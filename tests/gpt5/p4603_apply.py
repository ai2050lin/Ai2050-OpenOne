"""Reload the same frozen suffix with three single-step adapter banks and a fixed independent perturbation."""
from p4603_forecast import *
@t.no_grad()
def run(p,d):
    check(E/'seal.json',p['design']['sealed'])
    doc,log,ids,x,score,group,block=setup62(p,d);del x
    dr=E/p['design']['source']/'local'
    y0=np.load(G/'h19.npy',mmap_mode='c')
    a,b0,c=[np.load(dr/s,mmap_mode='c')for s in ['a.npy','d.npy','probe.npy']]
    U=t.from_numpy(np.load(E/'plan.npz')['coef']).cuda().float()
    N,W=ids.shape;n=N//16
    # per pair: (3 methods * 2 directions * 16 questions), (4 backgrounds * 2 * 4 withheld prompts)
    y=t.empty((n,128,W,5120),device='cuda')
    ix=np.arange(N).reshape(n,16)
    indices=t.tensor(np.c_[np.tile(ix,(1,6)),np.tile(ix[:,receivers],(1,8))].ravel(),device='cuda')
    explicit=[];normdev=[];log('load',0,22)
    with group(19,20)as layers:
        for i in range(n):
            taps=[];h=block(layers[0],t.from_numpy(y0[16*i:16*i+16]).cuda(),taps=taps)
            if not i:baseline=h.clone()
            u=taps[-1][0].flatten(0,1)
            A=t.from_numpy(a[i]).cuda().flatten(0,1)
            D0=t.from_numpy(b0[i,use]).cuda()
            B=t.from_numpy(c[i]).cuda()
            prod=u@A.T
            for j in range(2):
                u0=A[(j*4)*W:(j*4+1)*W]
                sq=((u0@u0.T)*(B[j]@B[j].T)).sum()
                need(float(sq)>0,'probe')
                test=((u@u0.T)@(B[j]*(.25/sq))).reshape_as(h)[receivers]
                y[i,96+4*j:100+4*j]=h[receivers]+test
                for k in range(3):
                    V=(D0*U[k,i,j,:,None,None]).flatten(0,1)
                    update=prod@V
                    if i in [0,82] and j==0:
                        dense=V.T@A
                        explicit.append(float((u@dense.T-update).abs().max()))
                        del dense
                    start=16*(k*2+j)
                    out=h+update.reshape_as(h)
                    y[i,start:start+16]=out
                    st=104+4*(k*2+j)
                    y[i,st:st+4]=out[receivers]+test
            if i%25==0:log('adapters '+str(i),1,22)
            del taps,out,h,u,A,D0,B,prod,V,test,update,u0
    del layers
    need(max(explicit)<.0005,'dense')
    log('written',2,22)
    for l in range(20,40):
        with group(l,l+1)as layers:
            for chunk in y.view(-1,W,5120).split(16):chunk.copy_(block(layers[0],chunk))
            del chunk
            baseline=block(layers[0],baseline)
        del layers
        log('block '+str(l),l-17,22)
    ref=score(baseline,slice(0,16)).cpu().numpy()
    rollback=float(abs(ref-np.load(G/'base.npy')[:16]).max())
    need(rollback<.0005,'baseline')
    z=score(y.view(-1,W,5120),indices).cpu().numpy().reshape(n,128,11)
    need(np.isfinite(z).all(),'finite')
    np.savez(d/'output.npz',main=z[:,:96].reshape(n,3,2,16,11),probe=z[:,96:].reshape(n,4,2,4,11),baseline=ref)
    save(d/'check.json',dict(explicit=explicit,rollback=rollback,probe=receivers,background=['base']+methods))
if __name__=='__main__':
    tag=sys.argv[-2];sealed63(tag)
    launch63(sys.argv[-1],run,source=tag,sealed=sha(E/'seal.json'))
