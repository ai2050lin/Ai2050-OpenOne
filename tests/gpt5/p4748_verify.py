from p4748_panel import *
from p4748_predict import strata
from p4748_score import main
from p4748_identity import score,joint
def verify(k):
    d=R/k
    for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
    assert sha(d/'pred.npy')==read(d/'prediction.json')['sha']and sha(d/'match.npz')==read(d/'match.json')['sha']
    assert read(d/'prediction.json')['when']<read(d/'plan.json')['when']and read(d/'plan.json')['seal']==sha(R/'seal.json')
    doc=read(R/(k+'.json'));mainDoc=read(prev/(k+'.json'));rows=mainDoc['rows'][:N]
    assert describe(k)==doc['model']==mainDoc['model']
    err=read(d/'audit.json')
    def compare(label,a,b,lim=.001):
        v=float(abs(a-b).max());assert v<lim,(label,v)
        err[label]=max(err.get(label,0),v)
    for g,src in [('chain',mainDoc),('identity',doc),('natural',doc)]:
        h=np.load(d/(g+'.npz'));x=h['logits'];tt=h['tokens'];v=h['values']
        assert np.isfinite(x).all() and np.isfinite(h['kl']).all()
        for j,(c,)in enumerate(src['cols']):
            sel=tt==c
            if sel.any():compare('top',v[sel],np.broadcast_to(x[...,j,None],v.shape)[sel])
    chain=np.load(d/'chain.npz');x=chain['logits'][:,:,:11].astype(float);u,v=np.triu_indices(11,1)
    sig=x[:,:,u]-x[:,:,v];E=((sig-sig[:1])**2).mean(-1)
    compare('E',E,np.load(R/(k+'_rows.npz'))['E'])
    compare('own',x[[0,9]],x[[1,11]],.01)
    a=np.load(d/'match.npz');p=a['pairs'];n=len(p)
    l=np.load(d/'natural.npz')['logits'][0]
    compare('cal',a['cal'],l[:2*n],.01)
    pp,ok=match(k,doc,a['cal']);assert np.array_equal(pp,p)and np.array_equal(ok,a['score'])
    y=np.load(d/'identity.npz')['logits'];compare('free',y[[0,2]],l[None,2*n:],.01)
    vec=np.load(d/'writes.npz');q=vec['lengths'];msk=(p>=0).all(1).repeat(2)
    compare('dose',q[:,1:,msk]/q[:,:1,msk],1)
    its=read(R/'items.json');assert its==build()
    for i,(r,w)in enumerate(p):
        for j,same in [(r,False),(w,True)]:
            if j<0:continue
            assert i!=j and all(its[j][f]==its[i][f]for f in ('q','season','color'))
            assert (its[j]['gold']==its[i]['gold'])==same
    priorLab=read(prior/'panel.json');pred=np.load(prior/k/'natural.npz')['logits'][0].reshape(2,2,-1,2,15)
    witness=[]
    for i,it in enumerate(its):
        j=it['source'];z=pred[:,:,j]
        both=(z[:,0,:,:11].argmax(-1)==priorLab[j]['color']).all()and(z[:,1,:,11:].argmax(-1)+11==priorLab[j]['season']).all()
        col=it['gold'];val=l.reshape(2,n,2,15)[:,i]
        winner=val[...,:11].argmax(-1)if col<11 else val[...,11:].argmax(-1)+11
        witness.append(both and (winner==col).all())
    witness=np.array(witness);expected=witness&witness[p[:,0]]&witness[p[:,1]]&(p>=0).all(1)
    assert np.array_equal(expected,np.load(R/(k+'_alias.npz'))['strict'])
    # Refit on a single held-out query without touching any of its seven companions. FP64 reference.
    early=np.load(prev/k/'early.npz');h=early['h8'];emb=early['h0'][0,:N]
    trace=np.load(prev/k/'history.npz')['trace'][-1,1,:N]
    w=np.load(prior/k/'energy.npz')['changes'][::2]
    out=np.load(d/'pred.npy',mmap_mode='r')
    frames=strata(rows);fold=np.arange(N)//8%4
    for f in range(4):
        idx=8*f
        tr=(fold!=f)&(frames==frames[idx])
        assert not set(rows[r]['name']for r in np.flatnonzero(tr))&set(r['name']for r in rows[idx:idx+8])
        base=0;test=0
        for layer,(a,z) in enumerate([(emb,emb),(h[0,:N],trace),(h[2,:N],h[2,:N])]):
            train=a[tr].astype(float);mu=train.mean(0)
            def unit(q):
                q=q-mu;return q/np.linalg.norm(q,axis=-1,keepdims=True).clip(1e-8)
            b=unit(train)
            base+=b@b.T;test+=unit(np.stack([a[idx],z[idx]]))@b.T
            if layer in (0,2):
                coef=np.linalg.solve(base+np.eye(len(b))*(layer+1)*.6,test.T).T
                target=w[:,tr].astype(float);constant=target.mean(1,keepdims=True)
                actual=coef@(target-constant)+constant
                if layer==0:compare('embed_fit',actual[:,0],out[1,:,idx],.01)
                else:
                    compare('train_mean',constant[:,0],out[0,:,idx],.01)
                    compare('raw_fit',actual[:,0],out[2,:,idx]+out[3,:,idx],.01)
                    compare('Z_fit',actual[:,1],out[4,:,idx],.01)
    write(R/(k+'_verify.json'),err);print(k,err,flush=True)
if __name__=='__main__':
    for k in sys.argv[1:] or MODELS:
        if 'wait' in sys.argv:break
        main(k);score(k);verify(k)
    if all((R/f'{k}_verify.json').exists()for k in MODELS):joint()
