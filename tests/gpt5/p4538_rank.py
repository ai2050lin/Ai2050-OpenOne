"""Diagnostic after near-zero full successes. Ranking the correct directed pair among all 110."""
import p4524_base
from p4538_pairs import *
K38=R38/'rank'
RANK38=dict(scope='Secondary on exposed material after sparse pair wins. No reformulation of the primary gate. Test whether there is weaker directional evidence using all 110 possibilities. Average rank of exact directed answer, per name averaged over both prompt orders. Midrank of exact ties in double precision. The labels score all 110 candidates only after ordering. Reversing donor order reverses all scores, guaranteeing expected rank 55.5 under the linked genus null without uniform color or independent cells. Preserve 8192 frozen linked permutations, Bonferroni across 3 fields x 2 views. Also show matched controls, omit Salvia, strong and no-white-yellow strata. Not a new evaluation or proof of encoding.')
def ranks38(q,log):
    from scipy.stats import rankdata
    m,a,y,g,gi,f=trials38();agg,W=weighted38(gi,f)
    v=panel28(V34);top=v['top'];mp=v['mapping'];ng=m['gen'][top]
    need(np.array_equal(top,np.unique(a))and len(mp)==8193,'null')
    ii,jj=np.searchsorted(top,a).T
    I,J=np.where((ng[:,None]==ng[None,:])&~np.eye(len(top),dtype=bool))
    ix=np.full((len(top),len(top)),-1);ix[I,J]=np.arange(len(I))
    l,r=np.where(~np.eye(11,dtype=bool));lookup=np.full((11,11),-1);lookup[l,r]=np.arange(110)
    truth=lookup[y[:,0],y[:,1]];w=1/np.bincount(gi)[gi]/len(g)
    samples={};panel={};rows=[];cases=[]
    for method,V in fields38().items():
        block=V[top[I]].astype(float)-V[top[J]].astype(float)
        z=block[...,l]-block[...,r]
        R=rankdata(-z,method='average',axis=-1)
        need((R+R[ix[J,I]]==111).all(),'rank reversal')
        T=R.mean(2).transpose(0,2,1)
        ranks=T[ix[ii,jj],truth]
        panel[method]=ranks
        draws=np.empty((len(mp),2))
        for s in range(0,len(mp),128):
            b=mp[s:s+128];batch=ix[b[:,ii],b[:,jj]];need((batch>=0).all(),'members')
            draws[s:s+len(b)]=np.einsum('ijk,j->ik',T[batch,truth],w)
        need(np.allclose(agg(ranks).mean(0),draws[0]),'obs')
        samples[method]=draws;panel[method+'Draw']=draws
        log(method,len(mp),len(mp))
    for scope,mask in dict(primary=np.ones(len(a),bool),noSalvia=g[gi]!='Lamiaceae|Salvia',
        strong=m['scope_strong'][m['scope_primary']],noWY=(y<9).all(1)).items():
        ids,index=np.unique(gi[mask],return_inverse=True)
        pool,W=weighted38(index,f[ids]);base=pool(panel['spelling'][mask])
        for method,draws in samples.items():
            vals=pool(panel[method][mask])
            for h,view in enumerate(['taxon','alias']):
                row=dict(scope=scope,view=view,method=method,n=int(mask.sum()),genera=len(ids),families=len(set(f[ids])),p='',adjust6='')
                summarize38(row,'rank',W@vals[:,h]);summarize38(row,'lift',W@(55.5-vals[:,h]))
                summarize38(row,'overSpelling',W@(base[:,h]-vals[:,h]))
                if scope=='primary':
                    row['p']=float((draws[:,h]<=draws[0,h]+1e-8).mean());row['adjust6']=min(1.,6*row['p'])
                    for k,u in enumerate(ids):cases.append(dict(method=method,view=view,genus=g[u],family=f[u],rank=vals[k,h]))
                rows.append(row)
    archive20(K38,**panel)
    return dict(detail=RANK38,expectation=55.5,distinctDonorPairs=len(I)),cases,rows
if __name__=='__main__':stage38(K38,ranks38,RANK38,[P38],['p4538_pairs.py'])
