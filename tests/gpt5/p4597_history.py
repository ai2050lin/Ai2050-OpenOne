from p4597_predict import *
def run():
    guard97()
    rr,n,d,c,i,j,f,E,H=setup97();c=c[:330]
    m=len(H[8]);q=rr[n:]
    g=Family(np.array([q[v['a']]['family']for v in c]))
    U=np.load(D/'grad1/local/basis.npz')['active']
    L=np.array([r['end']-5 for r in q]);off=np.r_[0,L.cumsum()]
    a,b0=[np.concatenate([np.arange(off[r[k]],off[r[k]+1]) for r in c])for k in 'ab']
    ix=np.r_[0,[L[r['a']] for r in c]].cumsum()
    def real(k):return raw(D96/'test1/local',k)[pos(q)[1]<11]
    Y=real(20)
    base=np.load(D/'loss.npz')
    def loss(Y0):
        delta=Y0-Y;ans={}
        for part,x in [('full',delta),('projected',delta@U)]:
            for s,k in [(1,'S'),(-1,'D')]:
                e=(((x[a]+s*x[b0])*.5)**2).mean(1,dtype=float)
                ans[part+k]=np.add.reduceat(e,ix[:-1])/np.diff(ix)
        return ans
    def shuffle(name,seed):
        length=np.array([r['end']-5 for r in name])
        perm=np.arange(len(name));rng=np.random.default_rng(seed)
        for z in np.unique(length):
            rows=np.flatnonzero(length==z);perm[rows]=rng.permutation(rows)
        offset=np.r_[0,length.cumsum()]
        return np.concatenate([np.arange(offset[v],offset[v+1]) for v in perm])
    def go(X,l,r,mode):
        T=H[l];u=hist(T,i[:m],j[:m]);v=hist(X,i[m:]-n,j[m:])
        if isinstance(mode,int):u=u[shuffle(rr[:n],mode)];v=v[shuffle(q,mode+10)]
        Z=X.copy()
        for k in range(11):
            dev=np.flatnonzero(j[:m]==k);held=np.flatnonzero(j[m:]==k)
            if not len(held):continue
            delta=H[r][dev]-T[dev];mu=delta.mean(0)
            Z[held]+=mu
            if len(dev)<10:continue
            def K(x,y):
                A=ip(x,T[dev]);B=ip(y,u[dev])
                if mode=='half':return .5*A
                if mode=='local':return A
                if mode=='add':return .5*A+.25*B
                return .5*A+.25*B+.25*A*B
            gram=K(T[dev],u[dev])+.5*np.eye(len(dev),dtype=np.float32)
            Z[held]+=la.solve(gram,K(X[held],v[held]).T,assume_a='pos').T@(delta-mu)
        return Z
    start=time.monotonic();count=0;out={}
    for where,X in [('E20',np.load(D/'in8.npy')),('H8to20',real(8))]:
        scores={}
        for mode in ['joint','half','local','add',4597,4598,4599]:
            z=go(go(X,8,14,mode),14,20,mode);scores[mode]=loss(z)
            count+=1;sec=time.monotonic()-start
            msg=f'{clock()} {where} {mode} {count}/14 elapsed={sec:.1f}s ETA={sec*(14-count)/count:.1f}s'
            with (D/'history.log').open('a',encoding='utf8')as fp:print(msg,file=fp,flush=True)
            print(msg,flush=True)
        out[where]={}
        for k,e in scores['joint'].items():
            for m0 in ['joint','local']:
                ref=base[where+'_'+k+'_'+m0]
                need(np.allclose(ref,scores[m0][k],rtol=.0001),'match')
            out[where][k]={tag:g.compare(e,scores[tag][k])['gain']for tag in ['half','local','add']}
            out[where][k]['shuffle']=g.compare(e,np.mean([scores[v][k]for v in [4597,4598,4599]],0))['gain']
    save(D/'history.json',out)
if __name__=='__main__':run()
