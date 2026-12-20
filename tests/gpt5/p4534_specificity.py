"""Does concordance track the REGISTERED hues more than unrelated directions?"""
import p4524_base
from p4534_contrast import *
V34=R34/'specificity'
def specific34(q,log):
    m=panel28(M34);e=panel28(E34);mask=m['scope_primary'];a,b=m['pair'][mask].T
    c=m['c'][mask];d=m['d'][mask];g=m['gen'];rows=[];cases=[];pan={}
    idx,W=weight34(m,mask);G=len(W[0]);wt=1./np.bincount(idx)[idx]/G
    n=8192;top=np.unique(np.r_[a,b]);rng=np.random.default_rng(4534)
    loc=np.searchsorted(top,a);loc2=np.searchsorted(top,b)
    perms=np.tile(np.arange(len(top),dtype=np.int16),(n+1,1))
    for gen in np.unique(g[top]):
        h=np.flatnonzero(g[top]==gen)
        perms[1:,h]=h[np.argsort(rng.random((n,len(h))),axis=1)]
    pan['mapping']=perms;pan['top']=top
    for h,key in enumerate(['Y','R']):
        v=e[key];z=v[a]-v[b];D=e['D'if key=='Y'else 'T'][mask]
        def moment(T):
            u,w=T[:,0],T[:,1]
            return np.stack([(u*w).mean(1),(u*u).mean(1),(w*w).mean(1)],1)
        def estimate(M):
            A=W@agg34(M,idx)
            return A[:,0]/np.sqrt(A[:,1]*A[:,2])
        # All 36 pairs among the remaining 9 hues for every observation pair.
        dis=np.zeros((len(a),3));counts=np.zeros(len(a),int)
        for i in range(11):
            for j in range(i):
                ok=(i!=c)&(i!=d)&(j!=c)&(j!=d)
                dis[ok]+=moment(z[ok,...,i]-z[ok,...,j]);counts+=ok
        need((counts==36).all(),'heldout hues')
        stat=estimate(moment(D));control=estimate(dis/36);row=dict(key=key,n=len(a),genera=G)
        ci21(row,'registered',stat);ci21(row,'unrelated',control);ci21(row,'gap',stat-control)
        cases.append(row);pan[key+'alt']=dis/36
        # Preserve all four outcomes for each plant. Permute only the species-label relation.
        V=v[top].transpose(0,3,1,2)
        draws=np.empty((n+1,3))
        for start in range(0,n+1,64):
            p=perms[start:start+64];x=p[:,loc];y=p[:,loc2]
            T=V[x,c]-V[x,d]-V[y,c]+V[y,d]
            if not start:need(abs(T[0]-D).max()<1e-8,'orientation')
            u=T[:,:,0];w=T[:,:,1]
            gs=(T.min((2,3))>EPS34).astype(float)@wt
            calc=lambda x:x.mean(2)@wt
            corr=calc(u*w)/np.sqrt(calc(u*u)*calc(w*w))
            draws[start:start+len(p)]=np.stack([gs,calc(T.mean(2)),corr],1)
            if start%1024==0:log(key,h*(n+1)+min(start+64,n+1),2*(n+1))
        need(abs(draws[0,2]-stat[0])<1e-8,'cos')
        for j,metric in enumerate(['ordered','signed','cos']):
            x=draws[:,j];p=float((x>=x[0]-1e-10).mean())
            rows.append(dict(key=key,metric=metric,observed=float(x[0]),null=float(x[1:].mean()),lo=float(np.quantile(x[1:],.025)),hi=float(np.quantile(x[1:],.975)),p=p,adjust6=min(1.,6*p)))
        pan[key]=draws
    archive20(V34,**pan)
    return dict(alt=cases,limit='Exploratory. Condition on fixed pair roster and hue axes; exchange four-response bundles among eligible members of the same genus. Sharp null of exchangeability within genus, not a pure identity test. Does not enforce overlap after re-pairing. Alternative-axis cosines pool moments across 36 unregistered color pairs, which can have different variances. No independence of shared species assumed.'),cases,rows
if __name__=='__main__':
    stage34(V34,specific34,'After seeing cross-view residual cosine. 8192 common within-genus shuffles on the primary set. Compare equal genus all-four signed order, mean D and energy cosine, raw and lexical residual; Bonferroni 6. Matched 36 disjoint axes; family intervals.',[E34,M34,S34,D34],['p4534_contrast.py','p4534_behavior.py','p4534_prediction.py','p4534_features.py'])
