"""Separate transferred identity, z9998 and next colour in full-vocabulary competition."""
import csv
from threadpoolctl import threadpool_limits
import p4467_trace as tr
from p4467_swap import np,nat,read,save,D,need,sh,ARMS,pair,parent,r,b,interval,f64,src,old,sr
def recognition(l,donors):
    former=f64(np.concatenate([sh.field(l,r.D,t)[:,3] for t in ['pilot','main']]))
    proto=former.reshape(128,8,2,-1).mean((0,2))
    ref=f64(sh.field(l,nat.D,'main')[:,3])
    part=np.arange(896)%2
    iy=np.arange(896)//16*2+part;other=iy[donors]
    result={}
    with np.load(D/f'hs{l}.npz') as states:
        for name in ARMS:
            A=f64(states[name])
            V=np.empty((896,112))
            for j in range(8):
                h=tr.positions(j)
                Z=tr.normalize(A[h]-proto[j])
                B=tr.normalize(ref[tr.positions(j^7)]-proto[j^7])
                V[h]=Z@B.T
            if name=='base':
                with np.load(tr.D/'cosines.npz') as raw:
                    need(np.max(np.abs(V-raw[f'hs{l:02d}_final'][:,:112]))<1e-10,'natural cosine')
            winners=V.argmax(1)
            tie=(V==V.max(1,keepdims=True)).sum(1)>1
            result[name]=dict(donor=(winners==other)&~tie,own=(winners==iy)&~tie)
    if l==25:need(np.array_equal(result['all']['donor'],result['base']['own'][donors]),'switch')
    return result
def ratio(x,y):
    denom=float(np.sum(y*y))
    return float((x*y).sum()/denom) if denom>1e-12 else None
@threadpool_limits.wrap(limits=6)
def score(q,s,first):
    rows=q['cases'][128:]
    n=len(rows)
    d=pair(rows)
    need(np.array_equal(np.load(D/'donors.npy'),d),'donor set')
    cluster=np.minimum(np.arange(n)//16,d//16)
    genus=np.array([x['genus']==rows[d[i]]['genus'] for i,x in enumerate(rows)])
    ids=np.arange(n)
    with (nat.D/'cases.csv').open(encoding='utf-8-sig') as h:
        good=np.array([v['match']==v['first_match']=='True' for v in csv.DictReader(h)])[128:]
    y0=np.load(D/'base.npz')['scores'];c=b.color(y0,q)
    need(np.array_equal(y0,np.load(nat.D/'main_base.npz')['scores']),'base')
    truth=np.array([x['gold'] for x in rows])
    need(np.all(truth[good]==c[good]),'truth')
    valid=good&good[d]
    diff=valid&(c!=c[d]);stable=valid&~diff
    g25=recognition(25,d);g33=recognition(33,d)
    picks={};vec={};unit={}
    with np.load(D/'z9998.npz') as z:
        for name in ARMS:
            unit[name]=f64(z[name])
            y=np.load(D/(name+'.npz'))['scores']
            picks[name]=b.color(y,q)
            vec[name]=y[:,:11].astype(float)-y[:,:11].astype(float).mean(1,keepdims=True)
    groups=[];data=[]
    for name in ARMS:
        donor=(c[d]==picks[name])&(c[d]>=0)
        retain=(c==picks[name])&(c>=0)
        for key,mask in [('overall',np.ones(n,bool)),('genus',genus),('different_genus',~genus),
                         ('correct_diff',diff),('correct_same',stable),('correct_diff_genus',diff&genus),
                         ('correct_diff_other',diff&~genus)]:
            groups.append(dict(label=name,scope=key,n=int(mask.sum()),pairs=len(set(cluster[mask])),
                donor25=int(g25[name]['donor'][mask].sum()),own25=int(g25[name]['own'][mask].sum()),
                donor33=int(g33[name]['donor'][mask].sum()),own33=int(g33[name]['own'][mask].sum()),
                donor_colour=int(donor[mask].sum()),retain=int(retain[mask].sum()),
                transfer9998=ratio((unit[name]-unit['base'])[mask],(unit['base'][d]-unit['base'])[mask]),
                transfer11=ratio((vec[name]-vec['base'])[mask],(vec['base'][d]-vec['base'])[mask])))
        for i,x in enumerate(rows):
            data.append(dict(case_id=name+'_'+x['case_id'],arm=name,query=x['case_id'],donor=rows[d[i]]['case_id'],
                genus=bool(genus[i]),pair=int(cluster[i]),strict_diff=bool(diff[i]),strict_same=bool(stable[i]),
                before=int(c[i]),after=int(picks[name][i]),target=int(c[d[i]]),
                donor25=bool(g25[name]['donor'][i]),donor33=bool(g33[name]['donor'][i]),unit=float(unit[name][i])))
    gap=interval(g25['recalc']['donor'].astype(float)-g25['mlp']['donor'],cluster)
    base=g25['base']['donor'].mean()
    rel=float((g25['recalc']['donor'].mean()-base)/(g25['all']['donor'].mean()-base))
    ok=gap['mean']>=.1 and gap['lo']>0 and rel>=.5
    test=[(picks[x][diff]==c[d][diff]).astype(float) for x in ['recalc','mlp','all']]
    effect=interval(test[0]-test[1],cluster[diff]) if diff.any() else None
    strong=bool(effect and effect['families']>=20 and test[2].mean()>=.5 and effect['mean']>=.1 and effect['lo']>0)
    return dict(identity=gap,normalized=rel,identity_pass=bool(ok),behavior=effect,behavior_pass=strong,
            field='Bootstrap cluster count in families field = unordered species pairs. Step 1 only.'),data,groups
