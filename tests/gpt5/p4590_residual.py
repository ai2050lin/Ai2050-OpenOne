from p4590_compare import *
from p4590_base import kernels
def test_form():
    d=verify90('path1')
    y=np.load(d/'scores.npz');s=cent((y['plus'].astype(float)-y['minus'])*10)[:N*4]
    tr=np.arange(0,N*4,2);te=tr+1;fm=np.repeat(fam9,2)
    k=kernels(doc['rows'][1][::2])
    form=k['form'];U=(form[:,None]==form).astype('f8')
    L=(k['lens'][:,None]==k['lens']).astype('f8')
    T=U+L+k['last']@k['last'].T
    B=T+k['bag']@k['bag'].T
    est={};a=np.zeros((N*4,5120))
    for l in range(8,32):
        a+=np.load(d/f'path{l}.npy',mmap_mode='r')[:4*N].sum(1,dtype=float)
        if l+1 not in (20,26,32):continue
        R=a@a.T;h=str(l+1)
        for f in np.unique(fm):
            i=fm!=f;j=~i;u=tr[i];v=te[j]
            mu=np.stack([s[u[form[i]==b]].mean(0)for b in [0,1]])
            def store(k,x):
                if k not in est:est[k]=np.empty_like(s[te])
                est[k][j]=x
            store('form',mu[form[j]])
            for name,mat,hasform in [('last',T,True),('bag',B,True),(h,R,False),(h+'joint',B,True)]:
                gram=np.zeros((len(u),len(u)));cross=np.zeros((len(v),len(u)))
                if hasform:
                    gram+=mat[np.ix_(i,i)]/mat.diagonal().mean()
                    cross+=mat[np.ix_(j,i)]/mat.diagonal().mean()
                if name.startswith(h):
                    gram+=R[np.ix_(u,u)]/R.diagonal()[u].mean()
                    cross+=R[np.ix_(v,u)]/R.diagonal()[u].mean()
                store(name,mu[form[j]]+cross@la.solve(gram+np.eye(len(u)),s[u]-mu[form[i]],assume_a='pos'))
    pred=s[te];data={};np.savez(D/'residual.npz',**est)
    for typ in ['all','within']:
        g=gen9[:,None]==gen9
        sel=g.sum(1)>1 if typ=='within' else np.ones(N,bool)
        wt=weights9(fam9[sel])
        def loss(x):
            v=(x-pred).reshape(N,-1)
            if typ=='within':v-=g@v/g.sum(1,keepdims=True)
            return wt@np.mean(v[sel]**2,1)
        base=np.min([loss(est[k])for k in ['form','last','bag']],0)
        data[typ]={k:ci(1-loss(x)/base)for k,x in est.items()}
        print(typ,sel.sum(),len(set(fam9[sel])),{k:np.round(v,3).tolist()for k,v in data[typ].items()})
    save(D/'residual.json',data)
if __name__=='__main__':test_form()
