"""Exact post-association derivatives. Only six Latin prompts enter colour optimisation."""
from p4604_associate import meta,route
from p4604_predict import *
def collect(p,d):
    check(O/'pred.json',p['design']['forecast'])
    first=O/jsonread(O/'pred.json')['assoc']/'local'
    doc,log,ids,x0,score,group,block=setup62(p,d);del x0
    sel,pairs,Z=groups64();n=len(sel);W=33
    h0=np.load(first/'h19.npy',mmap_mode='c')
    half=p['design']['step']!=1
    train=[0,1,2,6,7,8];M=n*4*6
    ix=(sel[:,None]*16+np.arange(16)).repeat(4,0).reshape(-1)
    pick=np.arange(n*4*16).reshape(-1,16)[:,train].ravel()
    if half:
        t0=O/p['design']['step']/'local'
        check(t0/'index.json',p['design']['history'])
        old=np.load(t0/'updates.npz')
        alpha=t.from_numpy(old['r'][:,1]).float().cuda()
        ds=np.load(t0/'d.npy',mmap_mode='c')
        ix=ix[pick]
    else:
        af=np.lib.format.open_memmap(d/'a.npy',mode='w+',shape=(n,4,6,W,17408),dtype='float32')
    N=len(ix);ixg=t.tensor(ix,device='cuda')
    log('B19',0,16)
    x=t.empty((N,W,5120),device='cuda')
    temp=ROOT/'tests/gpt5_temp'/('p4604_'+p['stage']);temp.mkdir(exist_ok=False)
    with t.no_grad(),group(19,20)as layers:
        for i in range(n):
            if not half:
                for j in range(4):
                    taps=[];sl=slice(64*i+16*j,64*i+16*j+16)
                    x[sl]=block(layers[0],t.from_numpy(h0[i,j]).cuda(),taps=taps)
                    af[i,j]=taps[-1][0][train].cpu().numpy()
            else:
                taps=[];h=block(layers[0],t.from_numpy(h0[i,1,train]).cuda(),taps=taps)
                u=taps[-1][0].flatten(0,1);v=t.from_numpy(ds[i,1]).cuda()
                B=(v[:,None]*alpha[i,...,None,None]*.5).flatten(2,3)
                x[i*24:i*24+24]=(h+(u@u.T@B).view(2,2,6,W,5120)).reshape(24,W,5120)
                del h,u,v,B
        del taps
    del layers
    if not half:
        af.flush();del af
        fields=meta([doc['rows'][i]for i in ix]);V=[];Q=[];errs=[]
    cuts=[20,24,28,32,36]
    with t.no_grad():
        for lo in cuts:
            np.save(temp/f'{lo}.npy',(x if half else x[pick]).cpu().numpy())
            with group(lo,lo+4)as layers:
                for j,L in enumerate(layers,lo):
                    vv=[];mm=[]
                    for i in range(0,N,16):
                        sl=slice(i,i+16)
                        if not half and 26<=j<=31:
                            h,u,m,e=route(L,x[sl],[f[sl]for f in fields],block)
                            x[sl]=h;vv.append(u[12:16]);mm.append(m[12:16]);errs.append(e)
                        else:x[sl]=block(L,x[sl])
                    if vv:V.append(t.cat(vv).cpu().numpy());Q.append(t.cat(mm).cpu().numpy())
                del L
            del layers
            log('read '+str(lo),2+(lo-20)//4,16)
    if not half:
        closure=float(t.stack(errs).max());need(closure<.0005,'QK')
        np.savez(d/'held.npz',V=np.stack(V,1).reshape(n,4,4,6,-1),M=np.stack(Q,1).reshape(n,4,4,6,-1),err=closure)
    x.requires_grad_(True);s=score(x,ixg)
    scores=s.detach().cpu().numpy().reshape(n,4,-1,11)
    if not half:
        err=float(abs(scores[:,0]-np.load(G/'base.npy').reshape(-1,16,11)[sel]).max())
        print('replay',err,flush=True);need(err<.0005,'replay')
        save(d/'check.json',dict(base=err,route=closure))
    np.save(d/'scores.npy',scores)
    grad=[]
    for col in ([None]if half else [0,1]):
        labels=Z.repeat(2,axis=1).ravel().repeat(6) if half else Z[:,col].repeat(24)
        loss=f63(s if half else s[pick],t.tensor(labels,device='cuda')).sum()
        g=t.autograd.grad(loss,x,retain_graph=col==0)[0]
        grad.append(g if half else g[pick])
    del x,s,loss,g
    for lo in reversed(cuts):
        f=temp/f'{lo}.npy';orig=t.from_numpy(np.load(f)).cuda();f.unlink()
        with group(lo,lo+4)as L:
            for i in range(0,M,16):
                sl=slice(i,i+16);u=orig[sl].detach().requires_grad_(True);h=u
                for layer in L:h=block(layer,h)
                for a,g in enumerate(grad):
                    v=t.autograd.grad(h,u,g[sl],retain_graph=a+1<len(grad))[0]
                    g[sl].copy_(v)
                del u,h,v,layer
        del L,orig
        log('grad '+str(lo),7+(36-lo)//4,16)
    temp.rmdir()
    out=t.stack(grad,1).reshape(n,4,6,len(grad),33,5120).transpose(2,3)
    if half:out=out.reshape(n,2,2,6,W,5120)
    np.save(d/'d.npy',out.cpu().numpy())
    A=np.load((t0 if half else d)/'a.npy',mmap_mode='c')
    budgets=np.load(R/'plan.npz')['norms'][8,sel]
    r=np.zeros((n,2,2,6)if half else(n,4,2,2,6))
    Ks=[]
    def gram(h):
        a=h.flatten(-3,-2);return a@a.transpose(-2,-1)
    for i in range(n):
        a=t.from_numpy(A[i,1] if half else A[i]).cuda()
        w=gram(a)if half else gram(a)[:,None]
        k=(w*gram(out[i])).view(*out[i].shape[:2],6,W,6,W).sum((-1,-3)).double().cpu().numpy()
        Ks.append(k)
        for idx in np.ndindex(r[i].shape[:-1]):
            side=idx[-1];base=3*side;other=3-base
            h=k[idx if half else idx[:-1]];h=(h+h.T)/2
            selg=[other,other+1,2,5];b0=np.eye(6)[base]
            w0=h[np.ix_(selg,selg)]
            b0[selg]=-np.linalg.solve(w0+1e-6*np.diag(w0.diagonal()),h[selg,base])
            b0*=budgets[i,side]*(.5 if half else 1)/np.sqrt(b0@h@b0)
            r[(i,*idx)]=b0
        if i%10==0:log('solve '+str(i),12+i//10,16)
    need(np.isfinite(r).all(),'finite')
    np.savez(d/'updates.npz',r=r,K=np.stack(Ks),budget=budgets)
    log('complete',16,16)
if __name__=='__main__':
    prev();k=sys.argv[-2]
    launch(sys.argv[-1],collect,forecast=sha(O/'pred.json'),step=1 if k=='first'else k,history=None if k=='first'else sha(valid(k)/'index.json'))
