"""Inspect pre-existing effects on positions after a changed name token before scheduling GPU."""
from p4544_base import *
def run(d,store):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta']
    f,h,r=[np.load(SRC43/k/'local/units.npz')for k in ['frame','heads','replay']]
    row,pos=f['row'],f['pos']
    for z in (r,h):
        require(np.array_equal(z['row'],row) and np.array_equal(z['pos'],pos),'alignment')
    require(np.array_equal(np.stack([row,pos]),np.array(np.where(diff|same))),'location')
    a,b,c=masks(diff,same);first=(diff|same).argmax(1)
    quality=f['quality'].astype(float)
    want=quality[:,0,0]
    require(np.allclose(r['metrics'][:,0,1],want),'actual z')
    heads=h['energy'].astype(float)
    require(np.allclose(h['amount'].sum(-1),heads,rtol=1e-4,atol=1e-7),'O projections')
    rows=[];energyrows=[];ex=[]
    for rec,ab,agg in cohorts(m,ix,raw):
        enabled=np.isin(row,ab)
        for tag,part in [('A',a),('B',b),('C',c),('before',same&~c)]:
            take=enabled&part[row,pos]
            if not take.any():continue
            E=want[take].sum()
            if tag=='before':require(E==0,'visibility')
            def frac(v):return v/E if E>0 else ''
            rows.append(dict(**rec,where=tag,pairs=int(part[ab[:,0]].any(1).sum()),tokens=int(take.sum()),positive=int((want[take]>0).sum()),
                onStart=int((take&(first[row]==pos)).sum()),shareZ=E/want[enabled].sum(),shareVO=heads[take].sum()/heads[enabled].sum(),
                **{k:frac((quality[take,i,2]-quality[take,i,3]).sum()) for i,k in enumerate(['fixed','frame','own'])},
                oracle=frac(quality[take,1,5].sum())))
        for ll in [1,2,3,4,6,8,11]:
            z=trace[ll-1,:, :,1,1]
            def mean(x):return agg([x[ab].mean(1)])[0,0]
            energyrows.append(dict(**rec,hs=ll,unchangedShare=mean(z[:,1])/mean(z.sum(1))))
    for i in np.flatnonzero((ids==1010)&(ids[np.arange(3000)^1]==4458)):
        for j0 in [i,i^1,i^2,i^3]:
            for n in np.flatnonzero(row==j0):
                ex.append(dict(id=ids[j0],position=pos[n],token=tok[j0,pos[n]],peer=tok[j0^1,pos[n]],z=want[n],VO=heads[n]))
    for key,g in [('slice',rows),('trace',energyrows),('example',ex)]:check41(d,key+'.csv',g,store)
    print(rows[:3],ex[:5])
if __name__=='__main__':
    p=protocol('reuse',dict(SCOPE44,reuse='How much of the P4543 pre-down z W-P energy and VO energy at A, B and C? Micro sums and split support. W-F source energy by layer, equal genus. No causal inference from size.'),['reuse'])
    trace=np.load(SRC43/'replay/local/intervene.npz')['traces'].astype(float)
    calc(p,run)
