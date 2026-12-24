"""Collect B19 factors once and keep held derivative diagnostics separate."""
from p4602_panel import *
def setup62(p,d):
    data.__globals__['MAT']=D/'panel.json'
    return data(p,d)
def priorcheck(doc,scores):
    before=np.asarray(doc['prior'])
    old=scores.reshape(-1,16,11)[:,:12].reshape(-1,2,2,3,11)[:,:,:,:2]
    return float(abs(old-before).max())
def collect(p,d):
    doc,log,ids,x,score,group,block=setup62(p,d)
    N,W=ids.shape;n=N//16
    log('input',0,21)
    def store_names(l,h):
        rr=doc['rows'];idx=[i for i in range(N) if i%16 in (0,3,6,9)]
        v=t.stack([h[i,u['start']:u['end']].mean(0)for i in idx for u in [rr[i]]])
        np.save(d/f'name{l}.npy',v.cpu().numpy())
    store_names(0,x)
    temp=ROOT/'tests/gpt5_temp'/('p4602_'+p['stage'])
    check_write(temp,10*2**30);temp.mkdir(exist_ok=False)
    with t.no_grad():
        for lo in range(0,40,4):
            if lo==8:store_names(8,x)
            if lo>=20:np.save(temp/f'{lo}.npy',x.cpu().numpy())
            with group(lo,lo+4)as layers:
                if lo==16:original=t.empty_like(x)
                for off in range(0,N,16):
                    h=x[off:off+16]
                    for j,L in enumerate(layers,lo):
                        if j==19:original[off:off+16].copy_(h)
                        h=block(L,h)
                    x[off:off+16].copy_(h)
                del L,h
            del layers
            if lo==16:
                np.save(d/'h19.npy',original.cpu().numpy());del original
            log(f'forward {lo}',lo//4+1,21)
    x.requires_grad_(True)
    y=score(x,slice(None))
    base=y.detach().cpu().numpy();diff=priorcheck(doc,base);print('prior',diff,flush=True)
    np.save(d/'base.npy',base)
    need(np.isfinite(base).all()and diff<.0005,'prior')
    signs=t.tensor([[r['new'],r['gold']]for r in doc['pairs']],device='cuda').repeat_interleave(16,0)
    v=y.gather(1,signs)
    grad=t.autograd.grad((v[:,0]-v[:,1]).sum(),x)[0]
    del x,y,v
    for lo in range(36,19,-4):
        f=temp/f'{lo}.npy';u=t.from_numpy(np.load(f)).cuda();f.unlink()
        with group(lo,lo+4)as layers:
            for i in range(0,N,16):
                source=u[i:i+16].detach().requires_grad_(True);h=source
                for L in layers:h=block(L,h)
                dx=t.autograd.grad(h,source,grad[i:i+16])[0]
                grad[i:i+16].copy_(dx)
            del L,source,h,dx
        del layers,u
        log(f'reverse {lo}',11+(36-lo)//4,21)
    temp.rmdir()
    # Down projection writes directly into residual. Its adjoint is the incoming B20 gradient.
    retained=[0,1,2,6,7,8]
    af=np.lib.format.open_memmap(d/'a.npy',mode='w+',dtype='float32',shape=(n,6,W,17408))
    df=np.lib.format.open_memmap(d/'d.npy',mode='w+',dtype='float32',shape=(n,6,W,5120))
    kernel=[]
    u=t.from_numpy(np.load(d/'h19.npy')).cuda()
    with t.no_grad(),group(19,20)as layers:
        for j in range(n):
            sl=slice(16*j,16*j+16);taps=[]
            block(layers[0],u[sl],taps=taps)
            ac=taps[-1][0];ad=grad[sl]
            af[j]=ac[retained].cpu().numpy();df[j]=ad[retained].cpu().numpy()
            def gram(a):
                y=a.flatten(0,1);return y@y.T
            k=(gram(ac)*gram(ad)).reshape(16,W,16,W).sum((1,3))
            kernel.append(k.cpu().numpy())
            if j%25==0:log(f'factor {j}/{n}',16+j*4//n,21)
    af.flush();df.flush();del af,df
    K=np.stack(kernel);np.save(d/'kernel.npy',K)
    mat=np.load(R85/'grad2/local/kernel.npz')['B19D']
    old=[q['old']for q in doc['pairs']if q['group']==85]
    truth=mat[old];dev=K[:len(old),:12,:12]
    mismatch=float(np.max(np.linalg.norm(dev-truth,axis=(1,2))/np.linalg.norm(truth,axis=(1,2))))
    print('kernel',mismatch,flush=True)
    need(np.isfinite(K).all()and mismatch<.001,'gram')
    save(d/'audit.json',dict(prior=diff,relative=mismatch,keys=retained));log('sealed',21,21)
if __name__=='__main__':launch62(sys.argv[-1],collect)
