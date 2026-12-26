from p4637_identity import *
from p4636_edit import solve,qp
def calc(U,x):
    return np.sqrt(np.einsum('ip,ij,jp',U.astype('d'),x@x.T,U.astype('d'),optimize=True))
def rescale(U,x,n):
    return U*(n/max(calc(U,x),1.e-14))
def contrastW(y):
    return y[...,COL]-y[...,9:10]
def correct(x,g,y,old):
    # Weight gradient row r = sum_t g_rt x_t^T. Block support is disjoint by question.
    a=np.zeros((30,66,1024))
    for j in range(3):a[j*10:j*10+10,j*22:j*22+22]=g[j]
    K=((x@x.T)@a).reshape(30,-1)@a.reshape(30,-1).T
    eye=np.vstack([np.eye(10),np.zeros((1,10))])
    R=eye[[COL.index(c)if c!=9 else 10 for c in range(11)]]
    opp=[c for c in range(11)if c!=1]
    D=R[1]-R[opp]
    B=np.linalg.pinv(K[10:,10:],rcond=1e-9)
    off=np.zeros(30);off[10:]=B@(contrastW(old[1:])-contrastW(y[1:])).ravel()
    basis=np.eye(30,10);basis[10:]=-B@K[10:,:10]
    L=basis@D.T
    rhs=1+y[0,opp]-y[0,1]-D@K[:10]@off
    coef=off+L@qp(L.T@K@L,rhs)
    return (coef@a.reshape(30,-1)).reshape(66,1024)
def apply_grad(U,x,g):
    return np.einsum('rcpd,rpd->rc',g,((x@x.T)@U).reshape(3,22,1024))
def differentiate(h,last,X,U,stage):
    # Q, K, X and the prefix through the B28 input do not change on a V-only edit.
    delta=dev(np.stack([((x@x.T)@u).reshape(3,22,1024) for x,u in zip(X,U)])).flatten(0,1)
    with t.no_grad():
        with s.layers(28)as ls:
            l=ls[0];z=h.clone()
            for j in range(0,len(z),18):
                r=slice(j,j+18)
                c=l.self_attn.v_proj.register_forward_hook(lambda m,args,v:v+delta[r])
                try:z[r]=s.block(l,z[r])
                finally:c.remove()
        xs=[]
        for k in range(29,40):
            xs.append(z.cpu());s.fwd(z,k,24)
            if k in [33,39]:s.log('step '+str(stage)+' B'+str(k),stage*40-35+k-28)
    z.requires_grad_(True);f=s.score(z,last)[:,:11]
    y=f.detach().cpu().numpy().astype(float)
    diff=label(f);b=t.stack([t.autograd.grad(diff[:,i].sum(),z,retain_graph=i<9)[0]for i in range(10)],1)
    del z,diff,f
    for k in range(39,27,-1):
        v=xs.pop().cuda()if k>28 else h
        if k==28:grad=t.empty((len(v),10,22,1024),device='cuda')
        with s.layers(k)as ls:
            l=ls[0]
            for j in range(0,len(v),24):
                r=slice(j,j+24);q=v[r].detach().requires_grad_();hold=[]
                def save(m,args,u):
                    hold.append(u+delta[r]);return hold[0]
                if k==28:c=l.self_attn.v_proj.register_forward_hook(save)
                try:a=s.block(l,q)
                finally:
                    if k==28:c.remove()
                for p in range(10):
                    d=t.autograd.grad(a,hold[0]if k==28 else q,b[r,p],retain_graph=p<9)[0]
                    (grad if k==28 else b)[r,p].copy_(d)
        if k in [37,32,28]:s.log('step '+str(stage)+' gradient '+str(k),stage*40-23+(40-k)*2)
    return y.reshape(-1,3,11),grad.cpu().numpy().reshape(-1,3,10,22,1024)
def run(doc):
    ret=lookup(doc);pp=read(H/'edit1/info.json')['panel'];rr=doc['rows']
    assert pp==panel(doc)
    ids=[i for a,b,c in pp for i in (a,b,b+1)]
    for a,b,c in pp:assert rr[a]['gold']==rr[b]['gold']!=1 and rr[b]['id']==rr[b+1]['id']
    h,last=inp([rr[i]for i in ids]);del h
    h=dev(np.stack([ret[i][0]for i in ids]))
    old=np.stack([ret[i][2][0]for i in ids]).reshape(-1,3,11).astype('d')
    g=np.stack([ret[i][1]for i in ids]).reshape(-1,3,10,22,1024)
    with s.layers(28)as ls:
        cap=.05*float(ls[0].self_attn.v_proj.weight.norm(dtype=t.float64))
        X=ls[0].input_layernorm(h).cpu().numpy().reshape(-1,66,s.H).astype('d')
    info=[];static=[];bare=[]
    for x,gg,y in zip(X,g,old):
        q,b=solve(x,gg,y[0],cap);info.append(b);static.append(q[1]);bare.append(q[0])
    static=np.array(static).astype('d');bare=np.array(bare).astype('d')
    current=static/3
    trajectory=[old];forecast=[];sizes=[];drift=[];y=old;prev=np.zeros_like(static)
    for stage in [1,2,3]:
        forecast.append(contrastW(y)+np.array([apply_grad(u-v,x,a)for x,u,v,a in zip(X,current,prev,g)]))
        sizes.append([calc(u,x)for u,x in zip(current,X)])
        if stage==3:break
        new,g0=differentiate(h,last,X,current,stage)
        def unit(t0):return t0/np.maximum(np.linalg.norm(t0.reshape(len(t0),-1),axis=1),1.e-20)[:,None,None,None]
        drift.append((unit(g.reshape(-1,10,22,1024))*unit(g0.reshape(-1,10,22,1024))).sum((1,2,3)).reshape(-1,3))
        y,g=new,g0;trajectory.append(y)
        prev=current;steps=[]
        for i,x in enumerate(X):
            u=prev[i]+correct(x,g[i],y[i],old[i])/(3-stage)
            steps.append(rescale(u,x,min(calc(u,x),cap)))
        current=np.stack(steps)
    arms=['static','dynamic','adaptive','matched','plain','minimum']
    pack=[]
    for x,u,v,b,m in zip(X,static,current,bare,info):
        pack.append([u,rescale(v,x,calc(u,x)),v,rescale(u,x,calc(v,x)),b,rescale(b,x,m['plain'])])
    pack=np.array(pack,dtype='f')
    norms=np.array([[calc(u,x)for u in w] for x,w in zip(X,pack)])
    assert np.isfinite(pack).all() and abs(norms[:,0]-norms[:,1]).max()<1.e-4 and abs(norms[:,2]-norms[:,3]).max()<1.e-4
    np.savez(s.out/'adapters.npz',X=X.astype('f'),U=pack)
    np.savez(s.out/'path.npz',y=trajectory,pred=forecast,norm=sizes,cos=drift)
    write(s.out/'info.json',dict(panel=pp,arms=arms,norm=norms.tolist(),audit=info,sha=sha(s.out/'adapters.npz')))
if __name__=='__main__':launch(run)
