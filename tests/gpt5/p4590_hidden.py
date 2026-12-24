from p4590_compare import *
def hidden():
    d=verify90('path1')
    y=np.load(d/'scores.npz');s=cent((y['plus'].astype(float)-y['minus'])*10)[:N*4]
    tr=np.arange(0,N*4,2);te=tr+1
    fm=np.repeat(fam9,2);wt=weights9(fam9)
    def err(x):return ((x-s[te])**2).reshape(N,-1).mean(1)
    results={};buf={};fit=np.load(D/'fit.npz')
    for k in ['zero','mean']:buf[k]=fit['all'+k]
    m=np.zeros((N*4,5120));a=np.zeros_like(m)
    for l in range(8,32):
        p=np.load(d/f'path{l}.npy',mmap_mode='r')[:4*N]
        m+=p[:,3];a+=p.sum(1,dtype=float)-p[:,3]
        if l+1 not in (20,26,32):continue
        lens=fit['allscaled'+str(l+1)]
        for key,q in [('res',a+m),('mlp',m),('attn',a)]:
            raw=q@q.T
            norm=np.sqrt(raw.diagonal())
            g=raw/np.outer(norm,norm)
            for name,k in [('raw',raw),('unit',g),('quadratic',(g+g*g)/2)]:
                pred=np.empty_like(s[te])
                for f in np.unique(fm):
                    u=tr[fm!=f];v=te[fm==f]
                    length=k.diagonal()[u].mean()
                    mu=s[u].mean(0)
                    pred[fm==f]=mu+k[np.ix_(v,u)]@la.solve(k[np.ix_(u,u)]+length*np.eye(len(u)),s[u]-mu,assume_a='pos')
                lab=f'{l+1}_{key}_{name}';buf[lab]=pred
                results[lab]={label:ci(1-(wt@err(pred))/(wt@err(other)))for label,other in [('zero',buf['zero']),('mean',buf['mean']),('lens',lens)]}
                print(lab,np.round(results[lab]['mean'],4),round(results[lab]['lens'][0],3))
    np.savez(D/'hidden.npz',**buf);save(D/'hidden.json',dict(plan=sha(D/'hidden.md'),results=results))
if __name__=='__main__':hidden()
