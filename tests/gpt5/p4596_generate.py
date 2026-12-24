from p4596_field import *
import scipy.linalg as la,scipy.sparse as sparse
import time
def raw(path,l):return np.load(path/f'h{l}.npy',mmap_mode='r')
def ip(x,z=None):return norm(x)@norm(x if z is None else z).T
def groups(rr):
    fam0=sorted({r['family']for r in rr},key=lambda x:key95('96'+x))
    return np.array([fam0.index(r['family'])%5 for r in rr],int)
def pos(rr):
    idx=np.array([(i,j)for i,r in enumerate(rr)for j in [*range(r['end']-5),*range(11,18)]])
    return idx.T
def emb(dr,rr):
    vocab={}
    for u in [D95/'dev1/local/embed.npz',dr/'question.npz']:
        b0=np.load(u);vocab.update(zip(b0['ids'],b0['E']))
    return np.stack([vocab[j]for r in rr for j in r['ids'][5:]])
def reconstruct(dr,rr,n,E,log):
    i,j=pos(rr)
    g=np.r_[groups(rr[:n]),np.full(len(rr)-n,-1)]
    h=np.zeros_like(E);prev=np.zeros((len(rr),5120),np.float32)
    a8,a20=raw(dr,8),raw(dr,20)
    need(np.array_equal(i[:len(a8)],np.load(dr/'pos.npz')['row']),'position')
    y8=np.empty_like(E);y20=np.empty_like(E)
    hist=norm(E)
    for k in range(18):
        ii=np.flatnonzero(j==k);row=i[ii];dev=(row<n);nd=dev.sum()
        if not len(ii):continue
        h[ii]=prev[row];prev[row]=.65*h[ii]+hist[ii]
        A=ip(E[ii],E[ii[:nd]]);B=ip(h[ii],h[ii[:nd]])
        K=.5*A+.25*B+.25*A*B
        for fold in range(-1,5):
            mask=g[row]==fold;idx=np.flatnonzero((~mask)&dev)
            if not mask.any():continue
            x=ii[idx];new=ii[mask]
            need(len(x)>0,'no training prefix')
            def estimate(kernel,query,y):
                mean=y.mean(0)
                if len(idx)<10:return mean
                return mean+query@la.solve(kernel+.5*np.eye(len(idx),dtype=np.float32),y-mean,assume_a='pos')
            train=K[idx][:,idx];query=K[mask][:,idx]
            y8[new]=E[new]+estimate(train,query,a8[x]-E[x])
            k0=ip(a8[x]);k1=ip(y8[new],a8[x])
            y20[new]=y8[new]+estimate(.5*(train+k0),.5*(query+k1),a20[x]-a8[x])
        log('role '+str(k)+' train='+str(nd),k+1,20)
    return y8,y20
def field(x,rr,n):
    # Materials have 2..11 name pieces. Center at training role means, no test normalization fit.
    i,j=pos(rr);N=len(rr)
    Z=np.zeros((N,5120),np.float32)
    G=np.zeros((N,N),np.float32);Q=G.copy()
    for k in range(18):
        sel=(j==k);r=i[sel]
        if not len(r):continue
        v=x[sel];u=v-v[r<n].mean(0)
        if k<11:Z[r]+=u
        a=ip(u)
        dest=G if k<11 else Q
        dest[np.ix_(r,r)]+=a
    def corr(m):
        d=np.sqrt(m.diagonal().clip(min=1e-6))
        return m/d[:,None]/d
    return (.4*corr(G)+.4*ip(Z)+.2*corr(Q)).astype(float)
def string_kernel(rr):
    r0=[];c=[];voc={}
    for i,r in enumerate(rr):
        name=r['text'].split('\n')[2].lower();ids=r['ids'][5:-7]
        words=[('t',s)for s in ids]+[('c',name[z:z+3])for z in range(len(name)-2)]+[('g',r['genus']),('len',len(ids)),('type',r['form']),('last',ids[-1])]
        for token in words:
            r0.append(i);c.append(voc.setdefault(token,len(voc)))
    mat=sparse.csr_matrix((np.ones(len(c)),(r0,c)),shape=(len(rr),len(voc)))
    G=(mat@mat.T).toarray();d=np.sqrt(G.diagonal())
    return G/d[:,None]/d
def pairs():
    r,d=panel96('dev');u,t0=panel96('test')
    need(not {z['family']for z in r}.intersection(z['family']for z in u),'families')
    return r+u,len(r),d,t0
def solve96(G,rr,n,d,t0,y,only=None):
    ids=np.flatnonzero([z['kind']=='color'for z in d])
    a,b1=[np.array([d[i][k]for i in ids]+[n+v[k]for v in t0]) for k in 'ab']
    target=y[ids];N=len(ids)
    f=groups(rr[:n])[a[:N]]
    fam=Family(np.array([rr[i]['family']for i in a[:N]]));w=fam.C.mean(0)
    mean=w@target[:,0]
    out=[];info=[]
    for sig,mode in [(1,0),(-1,1)]:
        K=(G[np.ix_(a,a[:N])]+G[np.ix_(b1,b1[:N])]+sig*(G[np.ix_(a,b1[:N])]+G[np.ix_(b1,a[:N])]))/4
        def infer(ix,v,ridge):
            Y=target[ix,mode];wt=w[ix]/w[ix].sum()
            u=wt@Y if not mode else np.zeros(11)
            mat=K[ix][:,ix].copy()
            # Weighted ridge, centered regression for C. M has exact odd symmetry.
            test=K[v][:,ix].copy()
            if not mode:
                m0=mat@wt
                test-=m0[None,:]+(test@wt)[:,None]-wt@m0
                mat-=m0[None,:]+m0[:,None]-wt@m0
            w0=la.solve(mat+np.diag(ridge/(len(ix)*wt)),Y-u,assume_a='pos')
            return u,test@w0
        options=[]
        for ridge in [.03,.3,3,30]:
            V=np.zeros((N,11));U=V.copy()
            for h in range(5):
                v=np.flatnonzero(f==h);idx=np.flatnonzero(f!=h)
                if len(v):U[v],V[v]=infer(idx,v,ridge)
            for alpha in [0.,.25,.5,.75,1.]:
                options.append((float(w@mse(U+alpha*V-target[:,mode])),ridge,alpha))
        loss,ridge,alpha=min(options)
        mu,z=infer(np.arange(N),np.arange(N,len(a)),ridge)
        out.append(mu+alpha*z)
        info.append(dict(oof=loss,ridge=ridge,alpha=alpha,zero=options[0][0]))
    return np.stack(out,1),info
def truth():
    return labels(np.load(D95/'dev1/local/trace.npz')['y40'][:len(panel96('dev')[1])])
def generate(dr,log,store=True):
    rr,n,d,t0=pairs()
    E=emb(dr,rr);y=truth()
    r8,r20=reconstruct(dr,rr,n,E,log)
    it=np.array([r['end']+2 for r in rr]).cumsum()-8
    need(len(E)==it[-1]+8,'ends')
    pred={};info={}
    for name,make in [('mean',lambda:np.zeros((len(rr),len(rr)))),('lex',lambda:string_kernel(rr)),('tail',lambda:ip(E[it]).astype(float)),('direct',lambda:field(E,rr,n)),('rec8',lambda:field(r8,rr,n)),('rec20',lambda:field(r20,rr,n))]:
        est,fit=solve96(make(),rr,n,d,t0,y)
        pred[name]=est;info[name]=fit
        print(name,fit,flush=True)
    ne=len(raw(dr,8))
    for key,u in [('h8',r8),('h20',r20)]:
        need(np.isfinite(u).all(),'finite')
        if store:np.save(D/(key+'pred.npy'),u[ne:])
    log('pred',19,20)
    if store:
        np.savez(D/'pred.npz',**pred);save(D/'fit.json',info)
    return pred
def main():
    guard96();dr=valid96('dev1')
    need(not (D/'seal.json').exists() and not (D/'test1').exists(),'sealed')
    now=time.monotonic()
    def log(tag,i,n):
        t0=time.monotonic()-now
        msg=f'{clock()} {tag} {i}/{n} elapsed={t0:.2f}s ETA={t0*(n-i)/max(1,i):.2f}s'
        print(msg,flush=True)
        with (D/'generate.log').open('a',encoding='utf8')as q:print(msg,file=q,flush=True)
    log('start',0,20)
    generate(dr,log)
    files=[D/k for k in ('protocol.md','formula.md','pred.npz','fit.json','h8pred.npy','h20pred.npy')]+[dr/'index.json',Path(__file__)]
    save(D/'seal.json',dict(inputs={p.resolve().relative_to(ROOT).as_posix():sha(p)for p in files},time=clock()))
    log('seal',20,20)
if __name__=='__main__':main()
