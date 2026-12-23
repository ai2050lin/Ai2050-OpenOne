"""Position splits, rank-constrained upper bound on the measured matrix only."""
from p4548_base import *
def region_data(layout):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout
    z=np.load(D/'basis/local/basis.npz')
    r,c=z['rows'],z['positions']
    require(np.array_equal([r,c],np.where(diff|same)),'rows')
    start=end-(diff|same).sum(1)
    a,b,cc=[t[r,c] for t in masks(diff,same)]
    train=split()[0]
    _,changed,_,tokens=descriptors(train.ravel())
    seen=np.unique(tokens[changed])
    fresh=~np.isin(tok[r,c],seen)&~np.isin(tok[r^1,c],seen)
    regions=dict(changed=a|b,first=a,later=b,hard=b&(c-start[r]>=2),sameAfter=cc,unseenBoth=fresh&(a|b))
    return r,c,regions
def iterate(layout):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout
    r,c,areas=region_data(layout)
    for rec,ab,_ in cohorts(X['meta'],ix,raw):
        for area,idx in areas.items():
            take=np.isin(r,ab)&idx
            if not take.any():continue
            cut=ab[np.isin(ab[:,0],r[take])]
            require(np.isin(r[take],cut).all(),'paired')
            code=ix[cut[:,0]];f=X['meta']['family'][code];g=X['meta']['genus'][code]
            info=dict(rec,n=len(cut),genera=len(set(g)),families=len(set(f)),area=area,positions=int(take.sum()))
            yield info,cut,take,group(f,g)
def pool(x,r,take,ab):
    s=np.zeros((3000,*x.shape[1:]),np.float64)
    np.add.at(s,r[take],x[take])
    return s[ab].mean(1)

def run(d,store):
    layout=layout42()
    X,raw,ix,u,j,ids,end,diff,same,tok=layout
    r,c,areas=region_data(layout)
    z=np.load(D/'basis/local/basis.npz');stats=z['stats']
    tab=z['table'][:,3].astype(float)
    ptr=np.searchsorted(z['keys'],tok[r,c])
    other=np.searchsorted(z['keys'],tok[r^1,c])
    left=np.load(SRC43/'formula/local/map.npz')['left'].astype(float)
    t=np.linalg.qr(left,mode='r')
    vec=(tab[other]-tab[ptr])@t.T
    require(np.allclose(sq(vec),stats[:,0,2],rtol=1.e-5,atol=1.e-12),'V compare')
    records=[];upper=[]
    for rec,ab,take,agg in iterate(layout):
        if rec['area']=='sameAfter':continue
        data=pool(stats,r,take,ab)
        for k,name in enumerate(ALTS):
            a,b,dy,loss=data[:,k].T
            row=dict(**rec,arm=name)
            ratios(row,agg,keep=(b,a),retention=(dy-loss,dy))
            if name=='dev484':row.update(keep='',keepLo='',keepHi='')
            records.append(row)
        if rec['order']==0 and rec['area'] in ['changed','later','unseenBoth']:
            select=take&(r%2==0)
            genus=X['meta']['genus'][ix[ab[:,0]]]
            _,inv,n=np.unique(genus,return_inverse=True,return_counts=True)
            idx=np.searchsorted(ab[:,0],r[select])
            Y=vec[select]/np.sqrt(n[inv[idx]])[:,None]
            s=np.linalg.svd(Y,compute_uv=False)
            energy=np.cumsum(s*s)/sq(s)
            def count(target):return int(np.searchsorted(energy,target)+1)
            upper.append(dict(**rec,distinct=len(set(tok[r[take],c[take]])),n50=count(.5),n90=count(.9),n99=count(.99),
                **{'max'+str(k):energy[min(len(s),k)-1]for k in [210,484,639]}))
    for name,items in [('geometry',records),('bound',upper)]:check41(d,name+'.csv',items,store)
    print(len(records),upper[0],flush=True)
if __name__=='__main__':
    calc(protocol('geometry',dict(SPEC48,analysis='Per group sum position-level energies, average directions, genus, bootstrap families. Later=different following first, hard=also third or later, sameAfter=unchanged after first, unseenBoth=neither ID among 441 changed dev IDs. Supplemental empirical bound: best rank-k reconstruction of these observed frozen writes at the same weights, redo SVD on FP32 stored outputs and left L promoted to double. Post hoc in-sample ceiling only. No selection.'),['geometry'],['basis']),run)
