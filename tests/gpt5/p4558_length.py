"""Post-audit specificity checks: position matched and excluded families; no change to primary results."""
from p4558_materials import *
CORE='8608fd984ef22054239e039a3d5733ea1be1a800985277760e3168714052382e'
def run(d,store):
    require(sha(D/'final.json')==CORE,'audit')
    src=field('names','scores');mat,_=old53()
    a,b=src['a'],src['b'];lengths=np.array([list(map(len,v['tokens']))for v in mat])
    eq=lengths[a]==lengths[b];new=src['newFamily'];same=np.array([mat[i]['gold']==mat[j]['gold']for i,j in zip(a,b)])
    H=score49(src['h16']).mean(3);base=score49(src['h0'][0]).mean(2)
    out=[];stats=[]
    for k,label in enumerate(['current','historical']):
        matched=eq[:,2]&eq[:,k]
        for sample,mask in [('all',src['all']),('changed',src['changed']),('changedSame',src['changedSame']),('strict',src['strict']),
                            ('allSame',same),('newFamily',new),('changedNew',src['changedNew']),('old',~new)]:
            for control,take in [('full',mask),('equal',mask&matched),('equal3',mask&eq.all(1)),('unequal',mask&~matched)]:
                if not take.any():continue
                items=[mat[i]for i in a[take]];g=meta49(items);agg=group49(items) if g['families']>=4 else None
                f,e,m,p=H[:,k][:,take]
                out.append(add(dict(**g,sample=sample,form=label,control=control),agg,dict(emb=base[k,take],F=f,C=e,M=m,P=p,
                    early=f-e,mid=p-m,overEmb=f-base[k,take]),{}))
    z=src['top'];gold=np.array([v['gold']for v in mat]);ok=z==gold[:,None,None,None]
    unseen=np.array([r['family'] not in {s['family']for s in doc()['subjects']}for r in mat])
    eligible=np.bincount(np.r_[a,b],minlength=len(mat))>0
    for label,idx in [('all',np.ones(len(mat),bool)),('new',unseen),('old',~unseen),('newPairs',unseen&eligible),('changedPairs',np.isin(np.arange(len(mat)),np.r_[a[src['changed']],b[src['changed']]]))]:
        for arm,j in [('native',0),('early',1),('mid',2),('prefix',3)]:
            y=ok[idx,...,j];o=ok[idx,...,0]
            stats.append(dict(group=label,arm=arm,n=len(y),six=int(y.all((1,2)).sum()),prompt=y.size,
                correct=int(y.sum()),lost=int((o&~y).sum()),gain=int((~o&y).sum()),
                white=int((z[idx,...,j]==9).sum()),whiteTruth=int((gold[idx]==9).sum())))
    check41(d,'sensitivity.csv',out,store);check41(d,'behavior.csv',stats,store)
if __name__=='__main__':
    spec=dict(SPEC,audited=CORE,method="Exploratory after third-name contrast did not replicate for outside families. Equal name token counts pairwise in chosen register and common. equal3 additionally requires other scientific name lengths equal. Raw behavior counts reported separately, no extrapolation from small matched strata.")
    calc(protocol('length',spec,['length','materials'],['third','materials','names']),run)
