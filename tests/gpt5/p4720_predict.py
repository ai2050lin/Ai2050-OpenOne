"""Sealed before mixed profiles or second-panel alias responses are measured."""
from p4720_run import *
def verified(tag,stage):
    p=R/stage/tag[0]
    for k,v in read(p/'done.json').items():assert sha(p/k)==v
    assert max(read(p/'audit.json').values())<.005
    assert read(p/'plan.json')['seal']==sha(R/('seal.json' if stage=='basis' else 'plan2.json'))
    return p
def outputs(a,key):
    return response(a[key])-response(a['common'][:len(a[key]) if key!='plant' else 12])[:,:,None,None,:]
def center(d):
    return d-d.mean(0)-d.mean(-2,keepdims=True)+d.mean((0,d.ndim-2),keepdims=True)
def ridge(k,ix,jx,lam):
    # centered both in sample and feature space, train statistics only
    left=k[np.ix_(ix,ix)].astype(float);right=k[np.ix_(jx,ix)].astype(float)
    right-=left.mean(0);left-=left.mean(0)
    right-=right.mean(1,keepdims=True);left-=left.mean(1,keepdims=True)
    return np.linalg.solve(left+lam*np.eye(len(ix)),right.T).T
def cross(gram,ker,d,fold):
    # r x order x naming x species x color. Predict interaction without any training outcomes of held genera.
    pred=np.zeros_like(d)
    for order in [0,1]:
        wr=ridge(ker[order].T,np.arange(12),80+np.arange(12),.08)
        for form in [0,1]:
            for f in range(5):
                i=np.flatnonzero(fold!=f);j=np.flatnonzero(fold==f)
                wd=ridge(gram[form],i,j,.25)
                y=center(d[:,order,form][:,i])
                pred[:,order,form][:,j]=np.einsum('ri,dj,ijc->rdc',wr,wd,y,optimize=True)
    return pred
def forward(tag):
    p=verified(tag,'basis');a=np.load(p/'test.npz');k=np.load(p/'kernels.npz')
    panel=read(R/'roster.json')
    gen=[row['genus']for row in panel['plants']]
    fold=np.array([sorted(set(gen)).index(g)%5 for g in gen])
    z=outputs(a,'profile')
    plant=outputs(a,'plant')
    m=curves()*np.sqrt(12)
    def mix(h,t=m):return np.einsum('pl,nrldc->nrpdc',t,h)
    pred=dict(m=m,fold=fold,local=mix(z),back=mix(z,m[:,::-1]),flat=mix(z,np.broadcast_to(m.mean(1,keepdims=True),m.shape)))
    for j in (0,8,14):
        ker=k['r'+str(j)][int(j>0)]
        d=k['d'+str(j)]
        pred['early'+str(j)]=mix(fit(ker,z[:80]))
        pred['plant'+str(j)]=cross(d.mean(0) if j else d[0],ker,plant,fold)
    u=a['raw'].astype(float).reshape(12,2,len(gen),-1)
    u=(u-u.mean(2,keepdims=True)).transpose(1,2,0,3).reshape(2,len(gen),-1)
    u/=np.linalg.norm(u,axis=2,keepdims=True)
    pred['plantV']=cross(u@u.transpose(0,2,1),k['r14'][1],plant,fold)
    pred['prior']=mix(z[:80].mean(0,keepdims=True))
    assert all(np.linalg.norm(v)>0 for v in pred.values())
    lock(R,tag+'_pred',pred,[R/'seal.json',Path(__file__)])
    print(tag,'sealed',time.strftime('%F %T'),np.linalg.norm(pred['plant14']))
if __name__=='__main__':
    old.verify(R/'seal.json');assert not (R/'plan2.json').exists()
    for key in MODELS:forward(key)
    files=[R/'seal.json',Path(__file__),ROOT/'tests/gpt5/p4720_run.py',R/'protocol.md']
    for tag in MODELS:files+=[R/(tag+'_pred.npz'),R/(tag+'_pred.json'),R/'basis'/tag[0]/'done.json',R/'basis'/tag[0]/'test.npz',R/f'{tag}.json']
    write(R/'plan2.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
