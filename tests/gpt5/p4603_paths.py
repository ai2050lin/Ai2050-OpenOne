"""Exact adjoint split by first backward prefix entry. Does not intervene on forward answers."""
from p4603_forecast import *
def run(p,d):
    check(E/'path.md',p['design']['path'])
    dr=E/'grad1/local';doc,log,ids,x,score,group,block=setup62(p,d);del x
    W=doc['width'];n=len(doc['pairs']);N=n*4
    ix=np.arange(n*16).reshape(n,16)[:,receivers].reshape(-1)
    ixg=t.tensor(ix,device='cuda')
    z=t.tensor([r['new']for r in doc['pairs']],device='cuda').repeat_interleave(4)
    ends=t.tensor([doc['rows'][i]['end']for i in ix],device='cuda')
    starts=t.tensor([doc['rows'][i]['start']for i in ix],device='cuda')
    prefix=(t.arange(W,device='cuda')[None]<ends[:,None])[:,:,None]
    name=prefix&(t.arange(W,device='cuda')[None]>=starts[:,None])[:,:,None]
    temp=ROOT/'tests/gpt5_temp'/('p4603_'+p['stage']);temp.mkdir(exist_ok=False)
    h0=np.load(G/'h19.npy',mmap_mode='c')
    x=t.from_numpy(h0[ix]).cuda()
    with t.no_grad():
        for lo in [19,20,24,28,32,36]:
            if lo>=20:np.save(temp/f'{lo}.npy',x.cpu().numpy())
            with group(lo,20 if lo==19 else lo+4)as layers:
                for i in range(0,N,12):
                    h=x[i:i+12]
                    for L in layers:h=block(L,h)
                    x[i:i+12].copy_(h)
                del h,L
            del layers
            log('start '+str(lo),1 if lo==19 else 2+(lo-20)//4,13)
    x.requires_grad_(True);s=score(x,ixg)
    err=float(abs(s.detach().cpu().numpy()-np.load(G/'base.npy')[ix]).max())
    need(err<.0005,'forward')
    g=t.autograd.grad(f63(s,z).sum(),x)[0].detach()
    del x,s
    groups=t.zeros((6,N,W,5120),device='cuda')
    def step(L,j,sl,h):
        inp=h.detach().requires_grad_(True);cache={}
        def hook(key):
            def record(module,args,y):cache[key]=y
            return record
        hooks=[getattr(L.self_attn,k+'_proj').register_forward_hook(hook(k))for k in ('o','k','v')]
        out=block(L,inp)
        for hd in hooks:hd.remove()
        def rev(a,b,c):
            return t.autograd.grad(a,b,c,retain_graph=True)
        inn,do=rev(out,[inp,cache['o']],g[sl])
        dk,dv=rev(cache['o'],[cache['k'],cache['v']],do*(~prefix[sl]))
        groupidx=0 if j<26 else (2 if j<32 else 4)
        for idx in range(groupidx,6):
            if j in [25,31,39]and idx//2==groupidx//2:continue
            curr=groups[idx,sl]
            curr.copy_(rev(out,inp,curr)[0])
        for k,(key,val)in enumerate([('k',dk),('v',dv)]):
            groups[groupidx+k,sl].add_(rev(cache[key],inp,val)[0]*prefix[sl])
        g[sl].copy_(inn)
    for lo in range(36,19,-4):
        file=temp/f'{lo}.npy';x=t.from_numpy(np.load(file)).cuda();file.unlink()
        with group(lo,lo+4)as layers:
            for i in range(0,N,8):
                sl=slice(i,i+8)
                with t.no_grad():
                    states=[x[sl]]
                    for L in layers[:-1]:states.append(block(L,states[-1]))
                for j in range(3,-1,-1):step(layers[j],lo+j,sl,states[j])
                del states,L
        del layers,x
        log('reverse '+str(lo),7+(36-lo)//4,13)
    temp.rmdir()
    def norms(x):return x.flatten(1).norm(dim=1)
    ref=np.load(dr/'d.npy',mmap_mode='c')
    h=t.from_numpy(ref[:,receivers].reshape(N,W,5120)).cuda()
    gradErr=float((norms(g-h)/norms(h)).max());del h
    prefixErr=float((norms(g*prefix-groups.sum(0))/norms(g*prefix)).max())
    print('residual',err,gradErr,prefixErr,flush=True)
    need(max(gradErr,prefixErr)<.001,'path split')
    # Keep each original pair as a separate observation for geometry and signed effects.
    B=t.cat([groups,(g*(~prefix))[None]],0);del groups
    def gram(mask):
        b=(B*mask).transpose(0,1).flatten(2)
        return (b@b.transpose(1,2)).cpu().numpy().reshape(n,4,7,7)
    nm=gram(name);pp=gram(prefix&(~name))
    A=np.load(dr/'a.npy',mmap_mode='c')
    coef=t.from_numpy(np.load(E/'plan.npz')['coef']).cuda().float()
    result=[]
    with t.no_grad(),group(19,20)as L:
        for i in range(n):
            taps=[];sl=slice(i*4,i*4+4)
            block(L[0],t.from_numpy(h0[ix[sl]]).cuda(),taps=taps)
            u=taps[-1][0].flatten(0,1)
            v=t.from_numpy(ref[i,use]).cuda()
            base=u@t.from_numpy(A[i]).cuda().flatten(0,1).T
            y=(base@(v[None,None]*coef[:,i,:,:,None,None]).flatten(2,3)).reshape(3,2,4,W,5120)
            result.append(t.einsum('ajrwf,krwf->ajrk',y,B[:,sl]).cpu().numpy())
    y=np.stack(result,axis=1);y[:,:,1]=y[:,:,1][:,:,[1,0,3,2]]
    exp=np.load(E/'plan.npz')['oracle'][...,receivers]
    closure=float(abs(y.sum(-1)-exp).max()/abs(exp).max())
    print('closure',closure,flush=True);need(closure<.001,'closure')
    np.savez(d/'paths.npz',name=nm,context=pp,parts=y)
    save(d/'check.json',dict(replay=err,grad=gradErr,prefix=prefixErr,closure=closure))
    log('checked',13,13)
if __name__=='__main__':
    sealed63('grad1');launch63(sys.argv[-1],run,path=sha(E/'path.md'),seal=sha(E/'seal.json'))
