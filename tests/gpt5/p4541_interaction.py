"""Fixed-query inner product term, distinct from multi-layer interaction."""
from p4541_route import *
def parts(raw,start,end,last):
    from scipy.special import softmax
    out=[]
    for n in range(0,len(raw),512):
        s=slice(n,n+512);data=unpack(raw[s]);other=np.arange(len(data))^1
        query=data[:,0];K=data[:,1:65];V=data[:,65:];p=np.arange(64)
        region=(p>=start[s,None])&(p<=end[s,None])
        def weights(k):return softmax(np.where(p<=last[s,None],(query[:,None]*k).sum(2)/np.sqrt(128.),-np.inf),1)
        A=weights(K);B=weights(np.where(region[...,None],K[other],K));d=B-A
        v=np.where(region[...,None],V[other]-V,0)
        sel=(d[...,None]*V).sum(1);value=(A[...,None]*v).sum(1)
        both=(B[...,None]*(V+v)).sum(1)-(A[...,None]*V).sum(1)
        product=(d[...,None]*v).sum(1)
        require(np.max(abs(both-sel-value-product))<1e-10,'identity')
        tail=(d[...,None]*v)[np.arange(len(data)),end[s]]
        out.append(np.stack([both,sel,value,product,tail],1))
    return np.concatenate(out)
def run(d,write):
    X=fields('eval');ids,tags,z,_=measured(X,DIR/'source/local')
    m=X['meta'];s,e=layout(X)[4:6];q=meta()[1];last=np.array([q[v]['pos'][-1] for v in m['qid'][ids]])
    rows=[]
    for l in HEAD:
        both,k,v,x,t=parts(z['qkv'+str(l)],s[ids],e[ids],last).transpose(1,0,2)
        if l==28:
            actual=unpack(z['post28']);emp=actual[:,4]-actual[:,2]-actual[:,3]+actual[:,0]
        for scope in ['primary','same']:
            ix=np.arange(5808).reshape(726,2,2,2)[tags==scope]
            for i in range(2):
                for j in range(2):
                    ab=ix[:,i,j];a=ids[ab[:,0]];agg=group(m['family'][a],m['genus'][a])
                    ss=lambda u:sq(u[ab]).mean(1)
                    proj=lambda u,y:dot(u[ab],y[ab]).mean(1)
                    row=dict(L=l,reg=i,order=j,pool=scope,n=len(a))
                    ratios(row,agg,partialR=(ss(both)-ss(x),ss(both)),coef=(proj(x,both),ss(both)),
                           tailR=(ss(x)-ss(x-t),ss(x)),sK=(proj(k,both),ss(both)),sV=(proj(v,both),ss(both)))
                    if l==28:ratios(row,agg,empR=(ss(emp)-ss(x-emp),ss(emp)))
                    else:row.update(empR='',empRLo='',empRHi='')
                    rows.append(row)
    check41(d,'interaction.csv',rows,write)
    print([(r['L'],r['reg'],r['order'],round(r['partialR'],4),round(r['coef'],4),str(r['empR'])[:7])for r in rows if r['pool']=='primary'])
if __name__=='__main__':
    p=plan(dict(note='Post-hoc reconstruction using original Q and name K and V at each head. Compare directly with B28 measured factorial difference. B30 clean context only, not B28-altered propagation. Algebra, not a forecast.'),['bridge','source','route','interaction'],['source','factor'])
    cpu('interaction',p,run)
