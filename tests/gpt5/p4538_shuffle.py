"""Exact expectation over genus-specific name relabeling. Linked P4534 mappings for randomization tails."""
import p4524_base
from p4538_pairs import *
N38=R38/'shuffle'
NULL38=dict(rule=SPEC38['pair'],null='Redistribute whole 4-prompt profiles without replacement within each P4534 eligible genus, keeping all true labels, pair eligibility and genus counts unchanged. Derive exact expectation from all ordered distinct donors and check 8192 common linked permutations. Standardized paired effect vs expected, bootstrap by family, descriptive Bonferroni 9 tails. Also report top, spelling-only and unadjusted same-genus means. Does not establish causal or label validity.')
def linked38(P):
    a=P[...,0]*11+P[...,1];ok=(P>=0).all(-1)
    return np.stack([np.where(ok[:,js].all((1,2))&(a[:,js]==a[:,js[0],0,None,None]).all((1,2)),a[:,js[0],0],-1)
                for js in ([0],[1],[0,1])],1)
def shuffle38(q,log):
    m,a,y,g,gi,f=trials38();agg,W=weighted38(gi,f)
    v=panel28(V34);top=v['top'];mp=v['mapping'];ng=m['gen'][top]
    need(np.array_equal(top,np.unique(a)) and len(mp)==8193,'frozen shuffles')
    ii,jj=np.searchsorted(top,a).T;truth=y[:,0]*11+y[:,1]
    blocks=[np.flatnonzero(ng==gen)for gen in g]
    I,J=np.where((ng[:,None]==ng[None,:])&~np.eye(len(top),dtype=bool))
    w=1./np.bincount(gi)[gi]/len(g)
    rows=[];cases=[];bundle={}
    for h,(method,V)in enumerate(fields38().items()):
        codes=linked38(pred38(V[top[I]],V[top[J]]))
        table=np.full((len(top),len(top),3),-1,np.int16);table[I,J]=codes
        need(np.array_equal(table[ii,jj],linked38(panel28(P38)[method])),'relation')
        observed=agg(table[ii,jj]==truth[:,None]);expect=np.empty_like(observed)
        for t,b in enumerate(blocks):
            names=table[b[:,None],b[None,:]].reshape(-1,3)
            n=len(b)*(len(b)-1)
            for k in range(3):
                count=np.bincount(names[:,k]+1,minlength=122)[1:]
                expect[t,k]=np.mean(count[truth[gi==t]]/n)
        draws=np.empty((len(mp),3))
        for start in range(0,len(mp),128):
            b=mp[start:start+128]
            hits=table[b[:,ii],b[:,jj]]==truth[None,:,None]
            draws[start:start+len(b)]=np.einsum('ijk,j->ik',hits,w)
        bundle[method]=draws;bundle[method+'ByGenus']=np.stack([observed,expect])
        need(np.max(abs(draws[0]-observed.mean(0)))<1e-10,'bootstrap')
        for t,view in enumerate(['taxon','alias','both']):
            z=draws[:,t];tail=float((1+np.sum(z[1:]>=z[0]-1.e-12))/len(z))
            row=dict(method=method,view=view,observed=float(z[0]),expected=float(expect[:,t].mean()),sample=float(z[1:].mean()),
                low=float(np.quantile(z[1:],.025)),high=float(np.quantile(z[1:],.975)),p=tail,adjust9=min(1.,tail*9))
            summarize38(row,'gain',W@(observed[:,t]-expect[:,t]));rows.append(row)
            for k,name in enumerate(g):
                cases.append(dict(method=method,view=view,genus=name,family=f[k],observed=observed[k,t],expected=expect[k,t]))
        log(method,h+1,3)
    archive20(N38,**bundle)
    return dict(design=NULL38,mappings=check34(V34),n=len(top),directed=len(I)),cases,rows
if __name__=='__main__':stage38(N38,shuffle38,NULL38,[P38],['p4538_pairs.py','p4534_specificity.py'])
