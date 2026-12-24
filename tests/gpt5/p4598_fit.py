"""Train on P4597 dev only. No held hidden states or held color responses."""
from p4598_panel import *
from safetensors import safe_open
methods=['local','fixed','roll','step','global','plain','dynamic']
def data98():
    panel=jsonread(D/'panel.json')
    check(Path(__file__).with_name('p4598_panel.py'),panel['code'])
    rr=panel96('dev')[0];n=len(rr)
    dr=D96/'dev1/local'
    H={k:raw(dr,k)[pos(rr)[1]<11] for k in [8,14,20]}
    rr=rr+panel['rows'];i,j=pos(rr);i,j=i[j<11],j[j<11]
    fold=np.r_[groups(rr[:n]),np.full(len(rr)-n,-1)][i]
    U=np.load(D97/'grad1/local/basis.npz')['active'][:,:64].copy()
    return rr,n,i,j,fold,H,U
def inputs(rr,n):
    w='model.embed_tokens.weight'
    f=jsonread(b.MODEL/'model.safetensors.index.json')['weight_map'][w]
    check(b.MODEL/f,ix['snapshot']['hashes'][f])
    ids=[t0 for s in rr[:n] for t0 in s['ids'][5:-7]]+[t0 for s in rr[n:] for t0 in s['token']]
    with safe_open(str(b.MODEL/f),framework='pt',device='cpu') as source:
        X=source.get_tensor(w)[ids].float().numpy()
    old=emb(D96/'dev1/local',rr[:n])[pos(rr[:n])[1]<11]
    need(np.array_equal(X[:len(old)],old),'embedding')
    return X
def branch(i,j,fold,X,T,Y,Z=None):
    # Zero and first-order terms kept separate. No target history beyond current role.
    m=len(T);h=hist(X,i,j);u=hist(T,i[:m],j[:m])
    base=X if Z is None else np.zeros((len(X),Z.shape[1]),np.float32)
    update=Y-T if Z is None else Z
    local=base.copy();joint=base.copy()
    weights=np.zeros(len(X),np.float32)
    for k in range(11):
        ii=np.flatnonzero(j==k);dev=ii[ii<m]
        if not len(ii):continue
        if not len(dev):
            need(k==10 and (fold[ii]==-1).all(),'only held last role')
            dev=np.flatnonzero(j[:m]==9)
        A=ip(T[dev]);B=ip(u[dev])
        C=ip(X[ii],T[dev]);E=ip(h[ii],u[dev])
        for f0 in np.unique(fold[ii]):
            idx=np.flatnonzero(fold[dev]!=f0);sel=fold[ii]==f0
            need(len(idx)>0,'train')
            new=ii[sel];ref=dev[idx]
            mu=update[ref].mean(0)
            a,b0=A[idx][:,idx],B[idx][:,idx]
            c,e=C[sel][:,idx],E[sel][:,idx]
            if k:weights[new]=1/(1+np.exp(4*(c.max(1)-e.max(1))))
            for out,K,Q in [(local,a,c),(joint,.5*a+.25*b0+.25*a*b0,.5*c+.25*e+.25*c*e)]:
                out[new]+=mu
                if len(idx)>=10:
                    w=la.solve(K+.5*np.eye(len(idx),dtype=np.float32),Q.T,assume_a='pos')
                    out[new]+=w.T@(update[ref]-mu)
    return local,joint,weights
def mixed(i,j,f,X,T,Y):
    l,v,g=branch(i,j,f,X,T,Y)
    return l+g[:,None]*(v-l),v,g
def gates(tree,features,Y,grad,ids,step,log):
    m=len(Y);dev=panel96('dev')[1]
    pairs0=[p for p in dev if p['kind']=='color']
    def tens(a):return t.as_tensor(a,dtype=t.float32)
    def coords(k):return np.concatenate([np.flatnonzero(ids==p[k]) for p in pairs0])
    a,h=coords('a'),coords('b')
    need(np.array_equal(step[a],step[h]),'pairs')
    data=tens(tree);G=tens(grad);target=tens(Y)
    x=tens(features);x=((x-x[:m].mean(0))/x[:m].std(0).clamp(min=.0001)).clip(-5,5)
    def losses(err):
        diff=err[a]-err[h]
        jac=t.zeros(2,int(ids.max())+1).index_add(1,t.tensor(ids),(G*err[None]).sum(-1))
        return t.stack([err.square().mean(),diff.square().mean(),jac.square().mean()])
    scale=losses(data[:m].mean(1)-target).clamp(min=1.e-14)
    fits={};out={};gw={}
    for tag in methods[4:]:
        t.manual_seed(4598)
        net=t.nn.Sequential(t.nn.Linear(x.shape[1],16),t.nn.Tanh(),t.nn.Linear(16,4))
        inp=t.zeros_like(x) if tag=='global' else x
        opt=t.optim.AdamW(net.parameters(),lr=.012,weight_decay=.02)
        for epoch in range(160):
            alpha=net(inp[:m]).softmax(1)
            err=(data[:m]*alpha[:,:,None]).sum(1)-target
            z=losses(err)/scale
            loss=z[:2].mean()+(z[2] if tag=='dynamic' else 0)
            opt.zero_grad();loss.backward();opt.step()
        with t.no_grad():
            g=net(inp[m:]).softmax(1)
            gw[tag]=g.numpy()
            out[tag]=(data[m:]*g[:,:,None]).sum(1).numpy()
            fits[tag]=dict(relativeTrainLoss=z.tolist(),mean=g.mean(0).tolist(),std=g.std(0).tolist(),
                           net={k:v.tolist()for k,v in net.state_dict().items()})
        log(tag)
    return fits,out,gw
def generate98(store=True):
    tick=time.monotonic();count=[]
    def log(tag):
        count.append(tag);k=len(count);sec=time.monotonic()-tick
        line=f'{clock()} {tag} {k}/11 elapsed={sec:.1f}s ETA={sec*(11-k)/k:.1f}s'
        print(line,flush=True)
        if store:
            with (D/'fit.log').open('a',encoding='utf8')as fp:print(line,file=fp,flush=True)
    guard98();log('checked')
    rr,n,i,j,f,H,U=data98();X=inputs(rr,n);m=len(H[8])
    need(len(X)==len(i),'rows');log('embed')
    Y=H[20]@U
    l,v,w=branch(i,j,f,X,X[:m],None,Y);log('direct')
    _,x8,_=branch(i,j,f,X,X[:m],H[8]);log('h8')
    z14,r14,w1=mixed(i,j,f,x8,H[8],H[14]);log('h14')
    _,r20,_=branch(i,j,f,r14,H[14],H[20]);log('roll')
    z20,_,w2=mixed(i,j,f,z14,H[14],H[20]);log('step')
    tree=np.stack([l,v,r20@U,z20@U],1)
    features=np.column_stack([j,w,w1,w2,(norm(hist(X,i,j))*norm(X)).sum(1),
        *(np.linalg.norm(u,axis=1)for u in [X,x8-X,z14-x8,z20-z14]),
        np.linalg.norm(tree-tree.mean(1,keepdims=True),axis=2)])
    proj=np.load(D97/'grad1/local/grad.npy',mmap_mode='r')@U
    fits,out,gw=gates(tree,features,Y,proj,i[:m],j[:m],log)
    for k,s in enumerate(methods[:4]):out[s]=tree[m:,k]
    need(all(np.isfinite(q).all()for q in out.values()),'finite')
    if store:
        np.savez(D/'pred.npz',**out);np.savez(D/'gates.npz',**gw,g8=w1[m:],g14=w2[m:])
        save(D/'fit.json',fits)
        np.save(D/'embed.npy',X[m:])
        paths=[D/s for s in ['protocol.md','formula.md','panel.json','pred.npz','fit.json','gates.npz','embed.npy']]+[Path(__file__),Path(__file__).with_name('p4598_panel.py'),D97/'final.json']
        save(D/'seal.json',dict(time=clock(),inputs={v.resolve().relative_to(ROOT).as_posix():sha(v)for v in paths}))
    log('finished')
    return out
if __name__=='__main__':
    need(not (D/'seal.json').exists(),'sealed')
    generate98()
