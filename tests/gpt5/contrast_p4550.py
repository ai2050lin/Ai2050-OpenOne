"""Post hoc matched window contrasts. Does not reopen the main manifest."""
from p4550_base import *
from p4550_native import ARMS,PROBE
from p4550_attention import groups
MAIN='fc2a46afa61002c5b8e4b41a935869a70b63db204ac6271e12038fd14c6b078f'
def run(d,store):
    z=np.load(D/'color/local/deltas.npz')
    x=np.load(D/'attention/local/byPair.npz')
    rows=[];by=panel()['items']
    for tag,m,agg in groups(by):
        for r in range(2):
            def score(k):return score49(x['full'][m,r,PROBE.index(k),0])
            u=score('inCue0');v=score('inCue12')
            for mode in ['native','fpRead']:
                y=z['name'+mode][m,r];f=y[:,0];E=sq(f)
                def err(k):return sq(f-y[:,ARMS['name'].index(k)])
                a=err('inCue0');b=err('inCue12')
                vals=dict(earlyMinusMidDamage=a-b,matchingEarlyMinusMidDamage=v-u,rateWorse=score49(a-b),
                          matchedEarly=score('control')-u,matchedMid=score('control')-v,matchedFull=score('control')-score('inCue'))
                row=summary49(dict(**tag,reg=r,mode=mode),agg,vals)
                ratios(row,agg,excess=((a-b),E),vsControl=(a-err('control'),E),viaCue=(err('00')-err('10'),E),
                       viaSuffix=(err('00')-err('01'),E),swapVvsK=(err('V')-err('K'),E))
                rows.append(row)
    check41(d,'windows.csv',rows,store)
    # Raw all-8 and correct counts for the assay. Pair resampling descriptive only.
    groups0=np.array([e['group']=='assay'for e in by]);gold=np.array([e['gold']for e in by])[groups0]
    y=z['namescore'][groups0,:,:,:,:,:11];hit=classify(y)==gold[:,None,None,:,None]
    c=hit.sum((1,2,3));exact=c==8
    stats=[]
    for j,key in enumerate(ARMS['name']+['alone']):
        stats.append(dict(arm=key,correct=int(c[:,j].sum()),both=int(exact[:,j].sum()),lost=int((hit[...,0]&~hit[...,j]).sum()),gained=int((~hit[...,0]&hit[...,j]).sum()),
            lower=int((c[:,0]>c[:,j]).sum()),equal=int((c[:,0]==c[:,j]).sum()),higher=int((c[:,0]<c[:,j]).sum())))
    check41(d,'assay.csv',stats,store)
    r=np.load(D/'identity/local/items.npz');_,_,pool=meta();ids=r['ids']
    st=read(D/'link/local/species.json')
    roster=[]
    for name,mask in [('all',np.ones(len(ids),bool)),('clean',r['plain'])]:
        agg=group(pool['family'][ids][mask],pool['gen'][ids][mask])
        def flag(k):return np.isin(ids[mask],st[k]).astype(float)
        full=flag('full')
        for part in st:
            a=flag(part)
            roster.append(summary49(dict(sample=name,part=part,n=int(mask.sum()),num=int(a.sum()),shared=int((a*full).sum())),agg,
                dict(rate=a,gain=a-full,vsLast=a-flag('last'))))
    check41(d,'stable.csv',roster,store)
if __name__=='__main__':
    require(sha(D/'final.json')==MAIN,'main')
    p=protocol('contrast',dict(SPEC,main=MAIN,posthoc='Compare intraname B0..11 vs B12..23 by paired excess squared error / total natural contrast energy, plus D sign rate loss. Common family resampling as in main, equal genera and paired score signs. Confirm arithmetic only, no independent replication. All-8 assay counts by pair and 2-layer stability. No new model run.'),['native','attention'],['identity','link','color','attention'])
    p['code'][Path(__file__).name]=sha(Path(__file__))
    calc(p,run)
