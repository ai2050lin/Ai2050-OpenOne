"""Post hoc diagnostic. Compare the two name registers on identical items and ask for single-item recovery."""
import p4524_base
from p4538_restricted import *
O38=R38/'individual'
IND38=dict(scope='noWY after seeing rank differences. Descriptive, no promotion or fine tuning. Directly test taxon rank minus alias rank on the same paired assignments. Test alias gain after removing spelling vs raw. For individual retrieval (11 choices, no supplied alternative), count each distinct species once within each genus. Use its own scores, then subtract the fixed mean of the OTHER eligible species in the selected noWY genus. Compare to exact same-genus relabeling expectation and 8192 common linked draws, no uniform color assumption. 3 fields x 2 methods x 2 views, correction local only. Subset membership is based on registered colors, cannot deploy this rule as-is.')
def individual38(q,log):
    from scipy.stats import rankdata
    m,a,y,g,gi,f=trials38();m0=(y<9).all(1);keys,index=np.unique(gi[m0],return_inverse=True)
    agg,W=weighted38(index,f[keys]);z=panel28(T38);K=panel28(K38);cases=[];rows=[]
    def tail(v):return float((v>=v[0]-1e-9).mean())
    for key in ['contrast','residual','spelling','aliasResidualAdvantage']:
        if key=='aliasResidualAdvantage':
            val=K['contrast'][m0,1]-K['residual'][m0,1]
            samp=z['noWYcontrast'][:,1]-z['noWYresidual'][:,1]
        else:
            val=K[key][m0,0]-K[key][m0,1]
            samp=z['noWY'+key][:,0]-z['noWY'+key][:,1]
        est=W@agg(val);need(abs(est[0]-samp[0])<1e-8,'same comparison')
        row=dict(contrast=key,p=tail(samp),adjust4=min(1.,4*tail(samp)))
        summarize38(row,'gain',est);cases.append(row)
    u=z['noWYDonors'];mp=z['noWYMap'];G,ix,n=np.unique(m['gen'][u],return_inverse=True,return_counts=True)
    need(np.array_equal(G,g[keys])and n.min()>=2,'individuals')
    C=m['gold'][u];w=1/n[ix]/len(G)
    single,_=weighted38(ix,f[keys]);pan={}
    for field,V in fields38().items():
        X=V[u];mu=(single(X)[ix]*n[ix,None,None,None]-X)/(n[ix,None,None,None]-1)
        for method,B in [('alone',X),('relative',X-mu)]:
            rank=rankdata(-B,axis=-1);per=rank.mean(axis=2).transpose(0,2,1)
            forecast=top38(B);ok=(forecast==C[:,None,None])
            observed=per[np.arange(len(C)),C]
            expected=single(per)[ix,C]
            draws=np.empty((len(mp),2))
            for start in range(0,len(mp),256):
                batch=mp[start:start+256]
                draws[start:start+len(batch)]=np.einsum('ijk,j->ik',per[batch,C],w)
            pan[field+method]=draws;pan[field+method+'Pred']=forecast
            for t,view in enumerate(['taxon','alias']):
                p=tail(-draws[:,t])
                row=dict(field=field,method=method,view=view,n=len(u),genera=len(G),families=len(set(f[keys])),
                         hits=int(ok[:,t].all(1).sum()),joint=int(ok.all((1,2)).sum()),p=p,adjust12=min(1.,12*p))
                for name,var in [('rank',observed[:,t]),('expected',expected[:,t]),('gain',(expected-observed)[:,t]),
                    ('hitRate',ok[:,t].all(1)),('jointRate',ok.all((1,2)))]:
                    summarize38(row,name,W@single(var))
                need(abs(row['rank']-draws[0,t])<1e-8,'single observed')
                rows.append(row)
        log(field,1,1)
    archive20(O38,**pan)
    return dict(detail=IND38,paired=cases),cases,rows
if __name__=='__main__':stage38(O38,individual38,IND38,[T38,K38],['p4538_pairs.py','p4538_rank.py','p4538_restricted.py'])
