from p4625_score import *
def main():
    check_write(Y,1<<25)
    d=read(Y/'design.json');rr=d['test'];n=len(rr)
    tr=np.load(Y/'route2/trace.npz')
    gram=tr['gram'][:,-n:].astype('d')
    half0=tr['half'][:,-2*n:].reshape(6,n,2,-1)
    init0=np.load(Y/'early1/h8.npy',mmap_mode='r')[-4*n:]
    ix=np.array([len(x)for r in rr for x in r['tokens']])
    ix=ix[:,None]+np.arange(-6,0)
    h=init0[np.arange(4*n)[:,None],ix].reshape(n,2,2,-1)
    start=(h[:,:,0]-h[:,:,1])*.5
    act=np.concatenate([start[None],half0])
    delta=np.diff(act,axis=0)
    trip=gram.reshape(6,n,2,4,2,4)
    mats=np.stack([trip[:,:,k,:,k,:]for k in [0,1]],2)
    resid=np.abs(sq(delta)-mats.sum((-1,-2)))/np.maximum(1e-10,sq(delta))
    assert resid.max()<.002,resid.max()
    gs=groups(rr,np.ones(n,bool))
    tab={}
    for tag in ['all','equal','bothEq','different','congeneric']:
        g=gs[tag]
        if not g.n:continue
        def paired(x):
            return g.mean(np.repeat(x[:,None],2,1))
        entries=[]
        for j in range(6):
            m=mats[j];diag=m.diagonal(axis1=-2,axis2=-1)
            den=m.sum((-1,-2))
            overlap=trip[j,:,0,:,1,:].diagonal(axis1=1,axis2=2)/np.sqrt(diag[:,0]*diag[:,1])
            entries.append(dict(block=j+8,change=np.sqrt(g.ratio(sq(delta[j]),sq(act[j]))).tolist(),
              share=[g.ratio(m[:,:,k].sum(-1),den)for k in range(4)],
              cross=[paired(overlap[:,k])for k in range(4)],
              contrib=g.ratio(dot(delta[j],act[6]-act[0]),sq(act[6]-act[0]))))
        tab[tag]=dict(blocks=entries,cos=[paired(cosine(z[:,0],z[:,1]))for z in act])
    table=tab['all']
    print('alias cos',np.round([c[0]for c in table['cos']],4))
    for r in table['blocks']:
        print(r['block'],np.round([t[0]for t in r['share']],3),np.round([t[0]for t in r['cross']],3),round(r['contrib'][0],3))
    tab['maxerr']=float(resid.max())
    write(Y/'ledger.json',tab)
if __name__=='__main__':main()
