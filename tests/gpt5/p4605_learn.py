from p4605_base import *
modes={'joint':0,'wrong':1,'none':2}
methods=[('sum',1),('protect',1)]+[(k,n)for n in (1,2)for k in modes]+[('joint',4),('joint',8)]
def pos(k):return modes.get(k,0)
def name(k,n,j):return f'{k}{n}_{j}'
tp=np.array([0,1,2,6,7,8]);N=192
def states(sd,ix):
    rows=np.load(sd/'ix.npz')['rows']
    return [np.load(sd/'plus.npy',mmap_mode='r')[np.searchsorted(rows,ix)],np.load(sd/'minus.npy',mmap_mode='r'),np.load(G/'h19.npy',mmap_mode='r')[ix]]
def solve(H,side,k):
    T=np.arange(32)*6+side*3;B=np.arange(32)*6+(1-side)*3
    P0=np.r_[B,B+1,np.arange(32)*6+2,np.arange(32)*6+5]
    sc=np.sqrt(np.diag(H));C=H/sc[:,None]/sc[None];w=np.zeros(N);w[T]=1
    if k=='protect':
        w[P0]=-np.linalg.solve(C[np.ix_(P0,P0)]+1e-4*np.eye(len(P0)),C[P0]@w)
    elif k!='sum':
        S=np.r_[T,P0]
        w[S]=np.linalg.solve(C[np.ix_(S,S)]+1e-4*np.eye(len(S)),w[S])
    w=w/np.sqrt(w@C@w)
    pred=C@w
    return w/sc, [pred[T].mean(),np.sqrt(np.mean(pred[P0]**2)),pred[T].min(),pred[T].std()]
def teach(p,d):
    info=p['design'];sd=U/info['shared']/'local'
    check(sd/'index.json',info['source']);check(U/'learn.md',info['rule'])
    doc,log,ids,x0,score,group,block=setup62(p,d);del x0
    sel,pairs,z,ix,_,far=ids5()
    pick=(16*np.arange(32)[:,None]+tp).ravel()
    rows=t.tensor(ix[pick],device='cuda')
    budget=np.linalg.norm(np.load(R/'plan.npz')['norms'][8,sel],axis=0)
    labels=t.tensor(np.repeat(z,6),device='cuda')
    states0=states(sd,ix)
    def cuda(x):return t.from_numpy(np.ascontiguousarray(x)).cuda()
    # Fixed B19 features. Each gradient matrix is D.T @ A with padded rows of D exactly zero.
    A=[];Y=[];K=[]
    with t.no_grad(),group(19,20)as L:
        for j,state in enumerate(states0):
            u=[];v=[]
            for xx in cuda(state[pick]).split(16):
                taps=[];v.append(block(L[0],xx,taps=taps));u.append(taps[-1][0])
            y=t.cat(v);a=t.cat(u).flatten(0,1)
            A.append(a.cpu().numpy());Y.append(y);K.append(a@a.T)
            del u,v,xx,taps,a,y
    del state,L,states0
    log('features',0,8)
    def grad(x,it):
        n=len(x);reps=n//N;cuts=[20,24,28,32,36]
        tf=ROOT/'tests/gpt5_temp'/('p4605_'+p['stage'])
        check_write(tf,n*33*5120*4*5);tf.mkdir(exist_ok=False)
        with t.no_grad():
            for lo in cuts:
                np.save(tf/f'{lo}.npy',x.cpu().numpy())
                with group(lo,lo+4)as L:
                    for h in x.split(16):
                        for l in L:h.copy_(block(l,h))
                    del h,l
                del L;log('forward '+str(lo),it*10+(lo-20)//4+1,80)
        x.requires_grad_(True)
        s=score(x,rows.repeat(reps))
        dx=t.autograd.grad(f63(s,labels.repeat(reps)).sum(),x)[0]
        sc=s.detach().cpu().numpy().reshape(reps,N,11)
        del x,s
        for lo in reversed(cuts):
            f=tf/f'{lo}.npy';orig=cuda(np.load(f));f.unlink()
            with group(lo,lo+4)as L:
                for i in range(0,n,16):
                    sl=slice(i,i+16);u=orig[sl].detach().requires_grad_(True);h=u
                    for layer in L:h=block(layer,h)
                    dx[sl].copy_(t.autograd.grad(h,u,dx[sl])[0])
                    del u,h,layer
            del L,orig;log('backward '+str(lo),it*10+6+(36-lo)//4,80)
        tf.rmdir()
        return dx.reshape(reps,N,33,5120),sc
    hist={};facts={}
    def old(k,n,j):
        return cuda(np.load(d/(name(k,n,j)+'.npy')))
    def start(j,key):
        if key is None:return Y[j]
        return Y[j]+(K[j]@old(*key)).reshape(N,33,5120)
    for it in range(8):
        jobs=[(k,n,j)for k,n in methods if n>it for j in range(2)]
        batches=[(i,None)for i in range(3)]if not it else [(pos(job[0]),job)for job in jobs]
        h=t.cat([start(j,key) for j,key in batches])
        grad0,scores=grad(h,it);del h
        need(np.isfinite(scores).all(),'score')
        if not it:
            err=float(abs(scores[2]-np.load(G/'base.npy')[ix[pick]]).max())
            print('base',err,flush=True);need(err<.0005,'score replay')
        for r,(m,key) in enumerate(batches):
            g=grad0[r].flatten(0,1)
            gram=((g@g.T)*K[m]).view(N,33,N,33).sum((1,3)).cpu().numpy().astype(float)
            gram=(gram+gram.T)/2
            need(np.isfinite(gram).all()and np.min(gram.diagonal())>0,'gram')
            facts[f'K{it}_{r}']=gram;facts[f's{it}_{r}']=scores[r]
            for k,n,j in jobs:
                if pos(k)!=m or (key is not None and key!=(k,n,j)):continue
                key0=name(k,n,j);r0,pr=solve(gram,j,k)
                alpha=r0*(budget[j]/n)
                inc=(grad0[r]*cuda(alpha).float()[:,None,None]).flatten(0,1)
                norm=lambda x:float(t.sqrt((x.double()*(K[m]@x).double()).sum()))
                dist=norm(inc)
                need(abs(dist*n/budget[j]-1)<.001,'budget')
                val=inc if not it else old(k,n,j)+inc
                total=norm(val)
                hist.setdefault(key0,[]).append(dict(step=it+1,slot=r,budget=budget[j],length=dist,net=total,projection=pr))
                facts[key0+'_'+str(it)]=alpha
                np.save(d/(key0+'.npy'),val.cpu().numpy());del inc,val
        del grad0,g
        save(d/'history.json',hist)
        np.savez(d/'stats.npz',**facts)
        log('update '+str(it+1),it+1,8)
    for i,a in enumerate(A):np.save(d/f'a{i}.npy',a)
    save(d/'check.json',dict(replay=err))
if __name__=='__main__':
    k=sys.argv[1];sd=ok5(k)
    launch5(sys.argv[-1],teach,source=sha(sd/'index.json'),shared=k,rule=sha(U/'learn.md'))
