"""Reload adapter factors into a fresh process. All inputs of a replica share its delta."""
from p4602_fit import *
@t.no_grad()
def apply62(p,d):
    check(D/'plan.json',p['design']['sealed'])
    dr=D/'grad1/local'
    doc,log,ids,x0,score,group,block=setup62(p,d)
    del x0
    log('reload',0,63)
    N,W=ids.shape;n=N//16
    ix=t.arange(N,device='cuda').view(n,16).repeat_interleave(2,0).reshape(-1)
    U=t.from_numpy(np.load(D/'plan.npz')['coef']).cuda().float()
    inp,adj,h0=[np.load(dr/f'{f}.npy',mmap_mode='c')for f in ['a','d','h19']]
    source=np.load(dr/'base.npy')
    all_scores=[];explicit=[]
    for k in range(0,9,3):
        check_write(D,200*2**20)
        y=t.empty((3,n,2,16,W,5120),device='cuda')
        if not k:base=t.empty((N,W,5120),device='cuda')
        with group(19,20)as layers:
            for i in range(n):
                sl=slice(16*i,16*i+16);taps=[]
                h=block(layers[0],t.from_numpy(h0[sl]).cuda(),taps=taps)
                if not k:base[sl].copy_(h)
                u=taps[-1][0].flatten(0,1)
                a=t.from_numpy(inp[i]).cuda().flatten(0,1);v=t.from_numpy(adj[i]).cuda()
                prod=u@a.T
                for j in range(3):
                    for side in range(2):
                        vc=(v*U[k+j,i,side,:,None,None]).flatten(0,1)
                        delta=prod@vc
                        if i==0 and side==j%2:
                            dense=vc.T@a
                            explicit.append(float((delta-u@dense.T).abs().max()))
                            del dense
                        y[j,i,side].copy_(h+delta.reshape_as(h))
                del taps,h,u,a,v,prod,vc,delta
        del layers
        need(max(explicit)<.0005,'explicit')
        log(f'B19 arms {k} to {k+2}',7*k+1,63)
        for l in range(20,40):
            with group(l,l+1)as layers:
                for h in y.view(-1,W,5120).split(24):h.copy_(block(layers[0],h))
                if not k:
                    for h in base.split(16):h.copy_(block(layers[0],h))
                del h
            del layers
            log(f'B{l} arms {k} to {k+2}',7*k+l-18,63)
        if not k:
            zero=score(base,slice(None)).cpu().numpy();del base
            rollback=float(abs(zero-source).max())
            print('rollback',rollback,flush=True)
            need(rollback<.0005,'rollback')
            np.save(d/'rollback.npy',zero)
        for j in range(3):
            z=score(y[j].view(-1,W,5120),ix).cpu().numpy().reshape(n,2,16,11)
            need(np.isfinite(z).all(),'values');all_scores.append(z)
        del y
        t.cuda.empty_cache()
    np.save(d/'scores.npy',np.stack(all_scores))
    save(d/'check.json',dict(explicit=explicit,rollback=rollback,absolute=True,arms=arms))
if __name__=='__main__':
    sealed()
    launch62(sys.argv[-1],apply62,sealed=sha(D/'plan.json'))
