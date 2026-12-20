"""Post-hoc non-white/non-yellow reference subset. Relabel only within this restricted pool."""
import p4524_base
from p4538_rank import *
T38=R38/'restricted'
REST38=dict(reason='Observed better alias-only ranks in noWY after the full test. Exploratory sensitivity, cannot convert to confirmation. Keep all 11 output hues. Within each eligible genus only permute the original noWY pool. Freeze the evaluation graph. Test 3 fields x both views x 2 pools (noWY and additional removal of possible name hints), seed 4538, 8192 mappings. Report conditional unadjusted and 12-tail diagnostics, not corrected for historical selection. Examine leave-one-family robustness, both orders, and 11-color accuracy. Exchangeability on this graph is an assumption.')
def restrict38(q,log):
    from scipy.stats import rankdata
    m,A,Y,G,idx,F=trials38();fields=fields38()
    rows=[];cases=[];bundle={}
    for key,mask in [('noWY',(Y<9).all(1)),('strictNoWY',(Y<9).all(1)&m['scope_strict'][m['scope_primary']])]:
        a=A[mask];y=Y[mask];ids,gi=np.unique(idx[mask],return_inverse=True);g=G[ids];f=F[ids]
        agg,W=weighted38(gi,f);w=1./len(g)/np.bincount(gi)[gi]
        top=np.unique(a);ng=m['gen'][top];ii,jj=np.searchsorted(top,a).T
        rng=np.random.default_rng(4538);mp=np.tile(np.arange(len(top),dtype=np.int16),(8193,1))
        for name in g:
            sub=np.flatnonzero(ng==name);mp[1:,sub]=sub[np.argsort(rng.random((8192,len(sub))),axis=1)]
        need((ng[mp]==ng).all()and (m['gold'][top]<9).all(),'pool')
        bundle[key+'Donors']=top;bundle[key+'Map']=mp
        I,J=np.where((ng[:,None]==ng[None,:])&~np.eye(len(top),dtype=bool))
        ix=np.full((len(top),)*2,-1);ix[I,J]=np.arange(len(I))
        l,r=np.where(~np.eye(11,dtype=bool));lookup=np.full((11,11),-1);lookup[l,r]=np.arange(110)
        u=lookup[y[:,0],y[:,1]]
        for method,V in fields.items():
            M=V[top[I]].astype(float)-V[top[J]].astype(float)
            R=rankdata(-(M[...,l]-M[...,r]),axis=-1).transpose(0,3,1,2)
            table=R.mean(3);raw=R[ix[ii,jj],u]
            need(np.array_equal(raw.mean(2),panel28(K38)[method][mask]),'rerank')
            boot=agg(raw);allrank=boot.mean(2)
            draws=np.empty((len(mp),2))
            for t in range(0,len(mp),128):
                p=mp[t:t+128];T=table[ix[p[:,ii],p[:,jj]],u]
                draws[t:t+len(p)]=np.einsum('ijk,j->ik',T,w)
            bundle[key+method]=draws
            hits=(panel28(P38)[method][mask]==y[:,None,None,:]).all((2,3))
            for h,view in enumerate(['taxon','alias']):
                v=draws[:,h];p=float((v<=v[0]+1e-8).mean())
                leave=[allrank[f!=s,h].mean()for s in set(f)]
                row=dict(scope=key,view=view,method=method,n=len(a),species=len(top),genera=len(g),families=len(set(f)),p=p,
                    adjust12=min(1.,12*p),nullMean=float(v[1:].mean()),leaveMin=min(leave),leaveMax=max(leave),hits=int(hits[:,h].sum()),
                    NP=boot[:,h,0].mean(),PN=boot[:,h,1].mean())
                summarize38(row,'rank',W@allrank[:,h])
                summarize38(row,'success',W@agg(hits[:,h]))
                summarize38(row,'vsSpelling',W@(agg(panel28(K38)['spelling'][mask])[:,h]-allrank[:,h]))
                rows.append(row)
                for k,name in enumerate(g):
                    cases.append(dict(scope=key,method=method,view=view,genus=name,family=f[k],rank=allrank[k,h],n=int((gi==k).sum())))
            log(key+method,len(mp),len(mp))
    archive20(T38,**bundle)
    return dict(spec=REST38),cases,rows
if __name__=='__main__':stage38(T38,restrict38,REST38,[K38,P38],['p4538_pairs.py','p4538_rank.py'])
