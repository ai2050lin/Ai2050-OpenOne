"""Influence and design precision. Keep identical quartets for c-d, neutral and switched-label analyses."""
import p4524_base
from p4536_quartet import *
from p4536_axis import *
from p4536_score import *
P36=R36/'precision'
PREC36=dict(rule='Exposed data only. Audit the between-scope change on exactly the quartet support. One shared contrast c-d versus the other 36 on both pairs, and own-label vs switched using the same nine foils. Average by genus and color-pair. For each summary also remove one family at a time. Conditional rough MDE=2.8*family bootstrap SE. No promises about future power or population counts.',precision='Check ±5 percentage point sensitivity and fraction of families with positive within-family effect. No equivalence claims. Do not create or sample new families.')
def precision36(q,log):
    m=panel28(M34);p=panel28(M36);j=panel28(J36);a=panel28(V36);s=panel28(S36)
    rows=[];cases=[]
    def table(scope,gen,fam,values):
        W=draw14(fam);W/=W.sum(1,keepdims=True)
        for key,v in values.items():
            est=W@v;row=dict(scope=scope,test=key,genera=len(gen),families=len(set(fam)))
            ci21(row,'effect',est);lo=[];wins=0
            for u in np.unique(fam):
                mask=fam==u;own=float(v[mask].mean());drop=float(v[~mask].mean());lo.append(drop);wins+=own>0
                cases.append(dict(scope=scope,test=key,family=u,genera=int(mask.sum()),effect=own,without=drop))
            row.update(positive=int(wins),minDrop=min(lo),maxDrop=max(lo),mde=float(2.8*est[1:].std(ddof=1)))
            rows.append(row)
    _,g,f,_,_,_=groups36(m,p,'primary')
    y=[x for x in readcsv16(V36)if x['scope']=='primary'and x['field']=='Y']
    need([v['genus']for v in y]==g.tolist(),'genus')
    val={k:np.array([float(v[k])for v in y])for k in ['reference','neither']}
    val['vsNeutral']=val['reference']-val['neither']
    field=book(S36)['fields'].index('item')
    for t,lab in enumerate(['Taxon','Alias']):
        for ref in ['carry','letters','output']:
            val['pooledVs'+ref+lab]=s['primary_pooled'][:,t,field]-s['primary_'+ref][:,t,field]
    table('triples',g,f,val)
    log('triples',1,2)
    q4=j['quartets'];i,b,k,l=q4.T;c=j['c'];d=j['d'];gg=m['gen'][i]
    g,loc,ids=np.unique(gg,return_index=True,return_inverse=True);f=m['family'][i[loc]]
    key,ix,n=np.unique(np.stack([ids,c,d],1),return_inverse=True,return_counts=True,axis=0)
    weights=1./n[ix]/np.bincount(key[:,0])[ids];agg=lambda v:np.bincount(ids,weights=weights*v)
    lookup={tuple(r):t for t,r in enumerate(a['uid'])}
    left=np.array([lookup[u] for u in zip(i,b,d)]);right=np.array([lookup[u]for u in zip(k,l,c)])
    for name,label in [('Y','observed'),('R','residual')]:
        V=a[name][...,2];z=(V[left]+V[right])/2
        val={k:agg(z[:,t])for t,k in enumerate(book(V36)['categories'])}
        val['vsNeutral']=val['reference']-val['neither']
        val['ownVsSwitched']=agg(j[label][:,2]);val['meanNet']=agg(j[label][:,5])
        table('quartet_'+name,g,f,val)
    log('quartets',2,2)
    return dict(rule=PREC36,check='All compared within the identical set at each scope. Foil assignment and joint color contrast measure different hypotheses.'),cases,rows
if __name__=='__main__':stage36(P36,precision36,PREC36,[M36,V36,J36,S36],['p4536_natural.py','p4536_score.py','p4536_axis.py','p4536_quartet.py'])
