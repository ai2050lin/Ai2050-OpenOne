"""Separate fruits, repeated question forms, and different-part values in the fixed-source checks."""
from p4796_readout import *
def run():
    panel=read(R/'panel.json')
    fruit={x['entity']for x in panel['rows']if x['kind']=='fruit'}
    with (atlas/'fixedPairs.csv').open(encoding='utf-8-sig')as f:data=list(csv.DictReader(f))
    doc=read(folder/'fixed.json')
    rows=[]
    for pop in ('all','fruit','fruitPair'):
        for new in ['False','True']:
            for kind in ('all','True','False'):
                ok=[x for x in data if x['new']==new and (x['different']==kind or kind=='all')and(pop=='all'or x['root']in fruit) and (pop!='fruitPair'or doc['pairs'][int(x['pair'])]['wrong']in fruit)]
                if not ok:continue
                r=dict(pop=pop,new=new,different=kind,n=len(ok),names=len(set(x['root']for x in ok)))
                for k in ['only','onlyCtrl','fixed','alias','wrong','altControl','wrongControl','normMLP','normAttention']:
                    by=collections.defaultdict(list)
                    for x in ok:by[x['root']].append(int(x[k]=='True'))
                    r[k]=sum(sum(y)for y in by.values());r[k+'Mean']=float(np.mean([np.mean(v)for v in by.values()]))
                rows.append(r)
                print(*[r[k]for k in ['pop','new','different','n','names','only','onlyCtrl','alias','wrong','normMLP','normAttention']],round(r['aliasMean']-r['wrongMean'],3))
    save(atlas/'scope.csv',rows)
if __name__=='__main__':run()
