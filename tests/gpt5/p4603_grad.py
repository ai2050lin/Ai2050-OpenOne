"""From saved hs19, reverse the downstream map and record per-layer adjoint increments."""
from p4603_base import *
def collect(p,d):
    doc,log,ids,x,score,group,block=setup62(p,d);del x
    N,W=ids.shape;n=N//16
    z=t.tensor([r['new']for r in doc['pairs']],device='cuda').repeat_interleave(16)
    temp=ROOT/'tests/gpt5_temp'/('p4603_'+p['stage']);temp.mkdir(exist_ok=False)
    h0=np.load(G/'h19.npy',mmap_mode='c');x=t.from_numpy(h0).cuda()
    mask=np.zeros((N,W),np.int64)
    for i,r in enumerate(doc['rows']):
        mask[i,r['start']:r['end']]=1;mask[i,r['end']:len(r['ids'])-1]=2;mask[i,len(r['ids'])-1]=3
    buckets=t.nn.functional.one_hot(t.tensor(mask,device='cuda'),4).float()
    probe=np.array([i for i in range(N) if i%16 in (0,6)])
    with t.no_grad():
        for lo in [19,20,24,28,32,36]:
            if lo>=20:np.save(temp/f'{lo}.npy',x.cpu().numpy())
            with group(lo,20 if lo==19 else lo+4)as L:
                for i in range(0,N,16):
                    h=x[i:i+16]
                    for layer in L:h=block(layer,h)
                    x[i:i+16].copy_(h)
                del layer,h
            del L
            log('forward '+str(lo),1 if lo==19 else 2+(lo-20)//4,16)
    x.requires_grad_(True);y=score(x,slice(None))
    err=float(abs(y.detach().cpu().numpy()-np.load(G/'base.npy')).max())
    print('replay',err,flush=True);need(err<.0005,'base')
    g=t.autograd.grad(f63(y,z).sum(),x,retain_graph=True)[0]
    v=t.autograd.grad((y[probe,7]-y[probe,5]).sum(),x)[0][probe].clone()
    del x,y
    power=t.zeros(20,5,N,4,device='cuda')
    def agg(a,b,sl):return t.einsum('nw,nwk->nk',(a*b).sum(-1),buckets[sl])
    for lo in range(36,19,-4):
        file=temp/f'{lo}.npy';x=t.from_numpy(np.load(file)).cuda();file.unlink()
        with group(lo,lo+4)as L:
            for i in range(0,N,16):
                sl=slice(i,i+16);h=x[sl].detach().requires_grad_(True)
                states=[]
                for layer in L:
                    states.append(h)
                    handle=layer.post_attention_layernorm.register_forward_pre_hook(lambda _,a:states.append(a[0]))
                    h=block(layer,h);handle.remove()
                dx=list(t.autograd.grad(h,states,g[sl]))+[g[sl]]
                for j in range(4):
                    before,middle,after=dx[2*j:2*j+3]
                    da=before-middle;dm=middle-after
                    power[lo+j-20,:,sl]=t.stack([agg(a,b,sl)for a,b in [(after,after),(dm,dm),(da,da),(before,before),(da,dm)]])
                g[sl].copy_(dx[0])
                del dx,h,states,before,middle,after,da,dm,layer
            for i in range(0,len(probe),16):
                sl=slice(i,i+16);u=x[probe[sl]].detach().requires_grad_(True);h=u
                for layer in L:h=block(layer,h)
                dv=t.autograd.grad(h,u,v[sl])[0]
                v[sl].copy_(dv)
                del u,h,dv,layer
        del L,x
        log('backward '+str(lo),7+(36-lo)//4,16)
    need(t.isfinite(power).all().item(),'power')
    np.save(d/'power.npy',power.cpu().numpy())
    np.save(d/'probe.npy',v.cpu().numpy().reshape(n,2,W,5120));del v
    np.save(d/'d.npy',g.cpu().numpy().reshape(n,16,W,5120))
    kernels=[];ad=[];act=[]
    last=t.tensor([len(r['ids'])-1 for r in doc['rows']],device='cuda').view(n,16)
    af=np.lib.format.open_memmap(d/'a.npy',mode='w+',dtype='float32',shape=(n,8,W,17408))
    with t.no_grad(),group(19,20)as L:
        for j in range(n):
            sl=slice(16*j,16*j+16);taps=[]
            block(L[0],t.from_numpy(h0[sl]).cuda(),taps=taps)
            a=taps[-1][0];af[j]=a[use].cpu().numpy()
            def gram(y):
                ix=(last[j,:,None]-t.arange(W,device='cuda')[None])%W
                h=y[t.arange(16,device='cuda')[:,None],ix].flatten(0,1)
                return (h@h.T).reshape(16,W,16,W).transpose(1,2)
            a0=gram(a);d0=gram(g[sl])
            kernels.append((a0*d0).sum((-1,-2)).cpu().numpy())
            ad.append(d0[receivers][:,use].cpu().numpy());act.append(a0[receivers][:,use].cpu().numpy())
            if j%25==0:log('kernel '+str(j),12+j*4//n,16)
    af.flush();del af
    K=np.stack(kernels);need(np.isfinite(K).all(),'kernel')
    np.savez(d/'grams.npz',K=K,A=np.stack(act),D=np.stack(ad))
    save(d/'check.json',dict(err=err,use=use,receive=receivers))
    log('finished',16,16)
if __name__=='__main__':launch63(sys.argv[-1],collect)
