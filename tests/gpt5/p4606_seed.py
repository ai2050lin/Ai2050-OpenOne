from p4606_base import *
def base6(p,d):
    doc,log,ids,x,score,group,block=setup62(p,d);del x
    plan=jsonread(V6/'panel.json')
    inputs=[q for a in plan['external']for q in a['inputs']]
    f=free(score);net=f['net']
    yy=net.load('model.embed_tokens')
    x=yy(t.tensor([q+[0]*(33-len(q))for q in inputs],device='cuda')).float()
    yy.to_empty(device='meta')
    ix,z,_=design6();idx=cuda(ix)
    par=np.load(SD/'params.npz')
    with t.no_grad():
        for lo in (0,4,7,8,12,16):
            if lo==7:
                with group(7,8)as l:
                    a=cuda(par['joint']);v=cuda(par['V'])
                    old=[];new=[]
                    for u in x.split(16):
                        taps=[];y=block(l[0],u,taps=taps);old.append(y)
                        new.append(y+(taps[-1][0]@a.T)@v)
                    x=t.cat(old+new)
                    del a,v,old,new,y,u,taps
                del l
            else:
                with group(lo,min(lo+4,7 if lo<7 else 19))as L:
                    for h in x.split(16):
                        for layer in L:h.copy_(block(layer,h))
                    del layer,h
                del L
            log('external '+str(lo),lo//4+1,17)
        np.save(d/'external.npy',x[256:].cpu().numpy())
        rows=np.load(SD/'ix.npz')['rows']
        h=cuda(np.load(SD/'plus.npy',mmap_mode='r')[np.searchsorted(rows,ix)])
        x=t.cat([h,x]);del h
        with group(19,20)as L:
            for y in x.split(16):y.copy_(block(L[0],y))
            del y
        del L
        base=x[:N].clone();np.save(d/'hs20.npy',base.cpu().numpy())
        stash={}
        for lo in range(20,40,4):
            stash[lo]=x[:N].clone()
            with group(lo,lo+4)as L:
                for h in x.split(16):
                    for layer in L:h.copy_(block(layer,h))
                del layer,h
            del L;log('forecast '+str(lo),6+(lo-20)//4,17)
        off=t.tensor([len(q)-1 for q in inputs]*2,device='cuda')
        logits=F.linear(net.net.model.norm(x[N:][t.arange(len(off),device='cuda'),off]),f['colors'])
        ext=t.stack([v.logsumexp(-1) for v in logits.split(list(map(len,p['choices'])),dim=-1)],1)
        np.save(d/'extscore.npy',ext.cpu().numpy().reshape(2,256,11))
        y=x[:N].clone()
    del x
    y.requires_grad_(True);s=score(y,idx)
    gg=[t.autograd.grad(f63(s,cuda(v)).sum(),y,retain_graph=j==0)[0]for j,v in enumerate((z,8-z))]
    old=np.load(LD/'stats.npz')
    err=float(abs(s.detach().cpu().numpy()-old['s0_0']).max())
    need(err<.0005,'score')
    np.save(d/'scores.npy',s.detach().cpu().numpy());del y,s
    for lo in reversed(range(20,40,4)):
        orig=stash.pop(lo)
        with group(lo,lo+4)as L:
            for i in range(0,N,16):
                sl=slice(i,i+16);u=orig[sl].detach().requires_grad_(True);h=u
                for layer in L:h=block(layer,h)
                for a,g in enumerate(gg):g[sl].copy_(t.autograd.grad(h,u,g[sl],retain_graph=not a)[0])
                del u,h,layer
        del L,orig;log('reverse '+str(lo),11+(36-lo)//4,17)
    D=t.cat(gg).flatten(0,1)
    A=cuda(np.load(LD/'a0.npy',mmap_mode='c'))
    K=A@A.T
    H=gram6(K,D)
    dev=float(np.linalg.norm(H[:N,:N]-old['K0_0'])/np.linalg.norm(old['K0_0']))
    need(dev<.001 and np.min(H.diagonal())>0,'kernel')
    np.save(d/'d.npy',D.cpu().numpy());np.save(d/'H.npy',H)
    save(d/'check.json',dict(held=256,replay=err,relative=dev));log('done',17,17)
def gram6(K,D):
    d=D.reshape(2,N*33,5120)
    out=t.empty((2,N,2,N),device='cuda')
    for i,j in [(0,0),(0,1),(1,1)]:
        val=d[i]@d[j].T;val.mul_(K)
        out[i,:,j]=val.view(N,33,N,33).sum((1,3));del val
    out[1,:,0]=out[0,:,1].T.clone()
    Y=out.view(2*N,2*N).cpu().numpy().astype(float)
    return (Y+Y.T)/2
if __name__=='__main__':start6(sys.argv[-1],base6)
