"""Descriptive check of unit reuse on five prespecified cases; no new interventions."""
from p4557_base import *
def run(d,store):
    m=doc();v=field('gates');rows=v['probeRows'];x=v['units'].astype(int)
    require(len(rows)==20 and x.shape==(8,20,2,10,32)and x.min()>=0 and x.max()<17408,'ids')
    ix=rows[::4]//4
    codes=[m['subjects'][i]['code'] for i in ix]
    require(set(codes)==set('CAVE8 LIPR SIDI2 TRCE9 SACA8'.split())and np.array_equal(rows.reshape(-1,4),ix[:,None]*4+np.arange(4)),'order')
    def sim(a,b):return len(a&b)/np.sqrt(len(a)*len(b))
    cases=[];totals=[];samples=[]
    for l in range(8):
        groups=[]
        for j,k in enumerate(rows):
            r=m['rows'][k];num=r['pos'][5]-r['pos'][4]
            require(0<num<10,'span')
            groups.append([set(x[l,j,b,1:num+1].ravel())for b in (0,1)])
            if k%4==0 and l<3:
                samples.append(dict(code=codes[j//4],layer=l,pieceID=r['ids'][r['pos'][4]+1],
                    prior=x[l,j,0,1,:5].tolist(),true=x[l,j,1,1,:5].tolist(),
                    overlap=len(set(x[l,j,0,1])&set(x[l,j,1,1]))))
        for b,kind in enumerate(['predict','real']):
            vals=[g[b]for g in groups];stats=[]
            for j,code in enumerate(codes):
                A,B,C,E=vals[4*j:4*j+4]
                common=A&B&C&E
                others=set.union(*(w for k,w in enumerate(vals)if k//4!=j))
                same=(sim(A,C)+sim(B,E))/2
                across=(sim(A,E)+sim(B,C))/2
                rival=np.mean([(sim(A,vals[k*4+3])+sim(B,vals[k*4+2]))/2 for k in range(5)if k!=j])
                stats.append([same,across,rival,len(common),len(common-others)])
                cases.append(dict(code=code,layer=l,source=kind,within=same,cross=across,control=rival,
                    shared4=len(common),absentOthers=len(common-others),units=sorted(map(int,common)),unique=sorted(map(int,common-others))))
            w=np.array(stats)
            totals.append(dict(layer=l,source=kind,within=w[:,0].mean(),cross=w[:,1].mean(),control=w[:,2].mean(),
                wins=int((w[:,1]>w[:,2]).sum()),shared4=int(w[:,3].sum()),absentOthers=int(w[:,4].sum())))
    for name,rr in [('case',cases),('summary',totals),('second',samples)]:check41(d,name+'.csv',rr,store)
if __name__=='__main__':
    spec=dict(SPEC,method="For each of five released examples, each block and each name, union of top 32 absolute product changes at each nonfirst name token. Intersection cosine across prefixes same form, opposite form, and four other plants opposite form. Intersection across four renderings, with and without exclusion of all other probes. Case series only; unrelated genera and unequal name lengths, no localization inference.")
    calc(protocol('units',spec,['units','gates'],['gates']),run)
