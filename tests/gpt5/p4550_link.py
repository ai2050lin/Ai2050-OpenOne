"""Match species within each equal-length pair. No position or label input to the identifier."""
from p4550_base import *
from p4549_measure import selection
def run(d,store):
    src=np.load(D/'identity/local/items.npz');q=cases()['eval'];items=q['items'];n=len(items)
    heads=read(SRC49/'freeze/local/freeze.json')['heads']
    z=np.load(SRC49/'test/local/field.npz')
    fields=z['heads'][:8*n];scores=z['score'][:8*n,:11].reshape(n,2,2,2,11)
    vals={};base=np.load(SRC49/'scored/local/byPair.npz')['base']
    g=np.array([a['gold']for a in items]);same=g[:,0]==g[:,1]
    ok=classify(scores)==g[:,None,None,:]
    sign=np.array([[1,-1],[-1,1]])
    for k,head in heads.items():
        odds,net,mass,site=selection(fields,head)
        vals[k]=score49(odds*sign).mean(2)
        vals[k+'L']=(odds*sign).mean(2)
        vals[k+'M']=(net*sign).mean(2)
    vals['vsControl']=vals['early']-vals['ctrl']
    vals['color']=ok.mean(2)
    vals['single']=base.mean(-1).transpose(0,2,1)[:,::-1,:]
    vals['change']=vals['color']-vals['single']
    rows=[];pool=meta()[2];stable={}
    for part in ['full','idf','nonfinal','last']:
        a,b,c=(src[f'all_{part}_{l}'][:,:,1].all(1)for l in (0,12,20))
        ids=src['ids'];flag=b&c
        stable[part]=ids[flag].tolist()
        print(part,'12+20',flag.sum(),'also input',(flag&a).sum(),'no trigram',(flag&src['plain']).sum())
        if part!='full':continue
        pairs=np.array([v['subj']for v in items]);si=np.isin(pairs,ids[flag])
        mix=si.sum(1)==1
        plain=np.array([v['plain']for v in items])
        for tag,mask in [('all',mix),('same',mix&same),('different',mix&~same),('plain',mix&plain)]:
            batch=[items[j]for j in np.flatnonzero(mask)];agg=group49(batch)
            for r in range(2):
                out={}
                for k,m in vals.items():
                    v=m[mask,r];u=v[si[mask]];w=v[~si[mask]]
                    out.update({k+'A':u,k+'B':w,k+'Gap':u-w})
                rows.append(summary49(dict(group=tag,reg=r,**meta49(batch)),agg,out))
        known=np.zeros((len(flag),2,2),bool)
        for row,entry in zip(pairs,base):known[np.searchsorted(ids,row)]=entry
        for name,subset in [('all',flag),('input',a&flag),('new',~a&flag),('others',~flag)]:
            print(name,'old four correct',known[subset].all((1,2)).sum(),'/',subset.sum())
        roster=[]
        for j,i in enumerate(ids):
            roster.append(dict(subject=int(i),names=pool['names'][i].tolist(),genus=str(pool['gen'][i]),family=str(pool['family'][i]),input=bool(a[j]),hs12=bool(b[j]),hs20=bool(c[j]),stable=bool(flag[j]),clean=bool(src['plain'][j]),single=int(known[j].sum())))
    check41(d,'mixed.csv',rows,store);check41(d,'roster.csv',roster,store)
    if store:save(d/'species.json',stable)
    else:require(read(d/'species.json')==stable,'identity')
if __name__=='__main__':
    p=protocol('link',dict(SPEC,bridge='After identity counts. Stable = all 8 unique top rankings at BOTH h12 and h20 whole spans. P4549 observed 726 equal-length pairs. For pairs with exactly one stable member compare per-query correct-slot attention, signed log odds and correct color on both members within same order and genus, not sign of paired odds. Require lower>0 both registers vs matched control and positive color gain beyond single questions before retaining a useful link. No independent confirmation.'),['link'],['identity'])
    calc(p,run)
