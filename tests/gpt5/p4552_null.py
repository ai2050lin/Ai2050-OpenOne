"""Permutation over entire common-name records, holding the mapping between scientific names fixed."""
from p4552_base import *
from p4552_three import records
def run(d,store):
    docs,pool,ids,_=records();cached=np.load(D/'three/local/items.npz')
    require(np.array_equal(ids,cached['ids']),'input')
    start=np.cumsum([0]+[z['pos'][0]-z['start']+1 for z in docs]);n=len(ids)
    retained=np.array([docs[a]['name'].split()[-1]==docs[b]['name'].split()[-1]for a,b in ids[:,:2,0]])
    rng=np.random.default_rng(4552)
    genus=pool['gen'][:n];gold=pool['gold'][:n];g=genus[:,None]==genus
    out={};rows=[];counts=20000
    for key,mask in [('all',g),('same',g&(gold[:,None]==gold))]:
        keep=mask.sum(1)>1
        ix=np.broadcast_to(np.arange(n),(counts,n)).copy()
        for i in range(n):
            sub=np.flatnonzero(mask[i])
            if sub[0]==i and keep[i]:ix[:,sub]=sub[np.argsort(rng.random((counts,len(sub))),axis=1)]
        relevant={}
        for layer in [0,12,20]:
            f=ROOT31/f'span{layer}.npy'
            require(sha(f)==read(ROOT31/'index.json')['files'][f.name],'span')
            x=np.memmap(f,mode='r',offset=128,dtype='<u2',shape=(start[-1],5120))
            h=unit(np.stack([unpack(x[start[i]:start[i+1]]).mean(0)for i in ids.ravel()])).reshape(n,3,2,-1)
            def mutual(a,b):
                ok=mask.copy()
                for j,k in np.ndindex(2,2):
                    v=h[:,a,j]@h[:,b,k].T
                    z=np.where(mask,v,-np.inf)
                    for axis in (0,1):
                        best=z>=z.max(axis,keepdims=True)-1.e-11
                        ok&=best&(best.sum(axis,keepdims=True)==1)
                return ok
            aligned=np.diag(mutual(0,1))
            paired=mutual(0,2)&mutual(1,2)
            relevant[str(layer)]=paired&aligned[:,None]
            require(np.array_equal(np.diag(relevant[str(layer)]),cached[key+'mean'+str(layer)][:,:,:,1].all((1,2))),'strict')
            relevant['toCommon'+str(layer)]=paired
        for pref in ['','toCommon']:
            relevant[pref+'both']=relevant[pref+'12']&relevant[pref+'20']
        for kind,m in relevant.items():
            out[key+kind]=m
            for sub,use in [('all',keep),('changed',keep&~retained),('retained',keep&retained),('four',mask.sum(1)>=4)]:
                natural=int(np.diag(m)[use].sum())
                null=m[np.arange(n)[None,:],ix][:,use].sum(1)
                rows.append(dict(group=key,criterion=kind,subset=sub,n=int(use.sum()),right=natural,expected=float((m.sum(1)[use]/mask.sum(1)[use]).sum()),
                    mean=float(null.mean()),q95=float(np.quantile(null,.95)),p=float((1+(null>=natural).sum())/(1+counts))))
    check41(d,'conditional.csv',rows,store);pack(d,'compatible.npz',out,store)
    print('cases',len(rows))
if __name__=='__main__':
    spec=dict(SPEC,posthoc='P4552 three produced eight species stable at 12 and 20. Hold fixed scientific aliases and every prompt, permute whole common name records within genus, secondarily within genus and gold color. Same permutation across two layers, all four prompt pairs and both directions. 20000 draws seed 4552. Test stable count and also requiring only both forms match common. Descriptive upper-tail diagnostics after exposure, no independent confirmation, morphology retained/changed split.')
    calc(protocol('null',spec,['three','null'],['three']),run)
