"""One coherent permutation per genus across all four-item tests, including all overlapping sets."""
import p4524_base
from p4538_exact import *
L38=R38/'linked'
LINK38=dict(scope='Noticed 13 raw vs 1.25 expected, but small weighted difference. Use all 32768 linked permutations of profiles sampled with seed 4538001. Compute registered genus-by-hue-balanced statistic first, then diagnostic unweighted counts and number of genera. Secondary nulls after selecting the issue. A profile includes all four prompts. Permutations leave all eligible combinations fixed and preserve their overlaps. Validate with direct index approach and exact enumeration from exact stage.')
def linkedQ38(q,log):
    m=panel28(M34);j=panel28(J36);a=j['quartets'];c=j['c'];d=j['d']
    V=fields38()['contrast'].reshape(-1,4,11).astype(float)
    g,gi,f,w,W=qweight38(m,a,j['primary']);old=readcsv16(X38,'pairs.csv')
    rng=np.random.default_rng(4538001);B=32768;stats=np.zeros((B+1,3));cases=[]
    for k,name in enumerate(g):
        sub=np.flatnonzero(gi==k);top=np.unique(a[sub]);n=len(top)
        perm=np.vstack([np.arange(n),np.argsort(rng.random((B,n)),axis=1)]).astype(np.int16)
        label=m['gold'][top];mt=np.searchsorted(top,a[sub])
        target=c[sub].astype(int)*11+d[sub]
        counts=np.zeros(B+1);rate=counts.copy()
        # perm maps donor -> recipient. Use a sparse join on the correct four recipient labels.
        if float(old[k]['expectation'])>0:
            need(old[k]['genus']==name,'order')
            loc=np.full((n,n,n,n),-1,dtype=np.int32)
            u,v,x,y=mt.T
            for l,r in [(u,v),(v,u)]:
                for h,t in [(x,y),(y,x)]:loc[l,r,h,t]=sub
            it=itertools.combinations(range(n),4)
            while batch:=list(itertools.islice(it,8192)):
                M=np.array(batch);z=stable38(V[top[M]])
                for U,key in zip(M[z>=0],z[z>=0]):
                    side,code=divmod(int(key),121);high,low=divmod(code,11)
                    s,r,t=SPLIT38[side];i,jj,h,l=U[[0,s,r,t]]
                    if high>low:i,jj,h,l=h,l,i,jj;high,low=low,high
                    if not np.any(target==high*11+low):continue
                    sel=np.flatnonzero((label[perm[:,i]]==high)&(label[perm[:,jj]]==high)&(label[perm[:,h]]==low)&(label[perm[:,l]]==low))
                    ix=loc[perm[sel,i],perm[sel,jj],perm[sel,h],perm[sel,l]]
                    ok=ix>=0;counts[sel[ok]]+=1;rate[sel[ok]]+=w[ix[ok]]
            del loc
        for z in [0,1,7,31]:
            inv=np.argsort(perm[z]);hits=stable38(V[top[inv[mt]]])==target
            need(hits.sum()==counts[z]and abs(w[sub][hits].sum()-rate[z])<1e-9,'join')
        cases.append(dict(genus=name,hits=int(counts[0]),sample=counts[1:].mean(),exact=old[k]['expectation'],observed=rate[0],mean=rate[1:].mean()))
        stats+=np.stack([rate/len(g),counts,counts>0],1)
        if k%6==0 or k==len(g)-1:log(name,k+1,len(g))
    rows=[]
    for h,method in enumerate(['balanced','raw','genera']):
        z=stats[:,h];p=float((z>=z[0]-1e-12).mean())
        rows.append(dict(method=method,observed=z[0],sample=z[1:].mean(),q95=np.quantile(z[1:],.95),q99=np.quantile(z[1:],.99),
            p=p,mcse=math.sqrt(p*(1-p)/B),adjust3=min(1.,3*p)))
    need(abs(stats[0,0]-book(X38)['actual'])<1e-10 and stats[0,1]==13,'balanced')
    archive20(L38,stats=stats)
    return dict(spec=LINK38,draws=B),cases,rows
if __name__=='__main__':stage38(L38,linkedQ38,LINK38,[X38,G38],['p4538_geometry.py','p4538_exact.py','p4538_pairs.py'])
