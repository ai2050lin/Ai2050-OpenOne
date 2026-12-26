"""Prefix collision control and within-genus separation on existing ablations."""
from p4643_base import *
from p4642_score import cos
def run(tag):
    check_write(W,1<<24)
    s0=verified(tag[0]+'map1');r=read(A/'panel.json')
    ix=np.load(s0/'design.npz')['test'];rr=[r[i]for i in ix]
    a=np.load(W/(tag+'_items.npz'));ii=a['ii'];b=a['b'];d=a['d']
    end=np.cumsum(np.bincount(ii))-1
    genus=end-np.array([o[tag]['k']for o in rr])
    assert all(rr[i]['two'] for i in range(0,len(rr),2))
    f=np.array([o['group']for o in rr]);name=np.asarray([o['genus']for o in rr])
    gold=np.array([o['gold']for o in rr])
    pairs=np.array([(i,j)for i in range(0,len(rr),2)for j in range(0,i,2)if name[i]==name[j]])
    i,j=pairs.T
    def code(k):
        return rr[k][tag]['ids'][:a['jj'][genus[k]]+1]
    assert all(code(u)==code(v) for u,v in pairs)
    L=np.bincount(ii)
    v=d[genus];dp=b[i]-b[j];dv=v[i]-v[j]
    hit=gold==b.argmax(1)
    mean=0.5*((v[i]**2).sum(1)+(v[j]**2).sum(1))
    scale=(dp**2).sum(1)
    pk=a['pk'];win=pk==genus;early=(pk<=genus)
    out=dict(n=len(i),genus=len(set(name[i])),before=int(early[::2].sum()),eligibleBefore=int((early&hit)[::2].sum()),hits=int(hit[::2].sum()),groups={})
    out['bothNames']=[int(win[::2].sum()),int((pk==end)[1::2].sum())]
    for key,sel in dict(all=i>=0,length=L[i]==L[j],same=(gold[i]==gold[j])&(L[i]==L[j]),different=(gold[i]!=gold[j])&(L[i]==L[j]),correct=(gold[i]!=gold[j])&hit[i]&hit[j],correctLength=(gold[i]!=gold[j])&hit[i]&hit[j]&(L[i]==L[j])).items():
        fam=f[i[sel]]
        o=dict(n=int(sum(sel)),families=len(set(fam)),species=len(set(pairs[sel].ravel().tolist())))
        if o['families']>=2:
            def ratio(x,y):return interval(cluster(fam,x[sel]),cluster(fam,y[sel]))
            o.update(responseSpread=ratio((dv**2).sum(1),mean),relativeBenefit=ratio(scale-((dp-dv)**2).sum(1),scale),peakBoth=int((win[i]&win[j]&sel).sum()),cos=ci34(fam,cos(v[i[sel]],v[j[sel]])))
            same=(b[i].argmax(1)==b[j].argmax(1))
            after=(b[i]-v[i]).argmax(1)==(b[j]-v[j]).argmax(1)
            o.update(beforeSame=int((sel&same).sum()),afterSame=int((sel&after).sum()))
        out['groups'][key]=o
    write(W/(tag+'_prefix.json'),out)
    print(out['groups']['length'])
if __name__=='__main__':run(sys.argv[1])
