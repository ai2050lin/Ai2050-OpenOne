"""Dual names from prior records plus an explicitly optimistic, quarantined dictionary scenario."""
import p4524_base
from p4536_lexicon import *
import itertools
def supply36(q,log):
    licence36(Q36)
    old=readcsv16(A35);src={v['code']:v for v in readcsv16(U35)}
    review=readcsv16(W36);add=defaultdict(list);support=set();warn=set()
    for v in review:
        add[v['code']].extend(json.loads(v['extra']))
        if v['status']=='support':support.add(v['code'])
        if v['status']=='discordant':warn.add(v['code'])
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    allrows=[v for v in old if allowed36(v)]
    groups=defaultdict(list)
    for j,v in enumerate(allrows):
        k=v['code'];a=safe35(tok,v['taxon']);need(bool(a),'taxon')
        choices=json.loads(v['aliases'])+add[k]
        if not choices:continue
        groups[(v['family'],v['genus'])].append(j)
    ts=[set(safe35(tok,v['taxon']))for v in allrows]
    opt=[json.loads(v['aliases'])+add[v['code']]for v in allrows]
    def quality(v,level):
        code=v['code'];z=src[code]
        if level=='catalog':return True
        if level=='prior':return v['conservative']=='True'
        return (v['conservative']=='True'or code in support)and z['altConflict']==z['partConflict']=='False'and code not in warn
    seen=defaultdict(set);best={};counts=Counter();subject=defaultdict(set)
    log('names',1,2)
    for gen,items in sorted(groups.items()):
        by=defaultdict(list)
        for j in items:by[allrows[j]['color']].append(j)
        for hue,ids in by.items():
            if len(ids)<2:continue
            outer=[k for k in items if allrows[k]['color']!=hue]
            for i,j in itertools.combinations(ids,2):
                for k in outer:
                    ids3=(i,j,k);r=[allrows[t]for t in ids3]
                    scientific=ts[i]|ts[j]|ts[k]
                    eligible=[[a for a in opt[g]if not scientific.intersection(a[4])]for g in ids3]
                    if not all(eligible):continue
                    def select(lex,new):
                        # different species must have different normalized aliases in every scenario
                        available=[[a for a in choices if (lex or a[1]!='lex')and(not new or a[3])] for choices in eligible]
                        if not all(available):return
                        for e in itertools.product(*available):
                            if len({inv.mat.canon(z[0])for z in e})==3:return e
                    for view,lex in [('catalog',False),('extra',True)]:
                        for new in (False,True):
                            pick=select(lex,new)
                            if not pick:continue
                            scope=['unasked' if new else 'all']
                            if r[0]['out34']=='True':scope.append('outUnasked'if new else 'out34')
                            for level in ['catalog','prior','optimistic']:
                                if not all(quality(z,level)for z in r):continue
                                for sub in scope:
                                    key=(view,sub,level)
                                    counts[key]+=1;seen[key].add(gen);subject[key].update(ids3)
                                    if level!='optimistic' or view!='extra':continue
                                    rec=dict(scope=sub,family=gen[0],genus=gen[1],c=hue,d=r[2]['color'],
                                        prior=sum(z['conservative']=='True'for z in r))
                                    for name,x,a in zip('ABC',r,pick):rec.update({name:x['code'],name+'Name':a[0],name+'Source':a[1],name+'Line':a[2]})
                                    cost=(-rec['prior'],sum(a[1]=='lex'for a in pick),ids3)
                                    if (sub,gen)not in best or cost<best[sub,gen][0]:best[sub,gen]=(cost,rec)
    summary=[]
    for view in ['catalog','extra']:
        for sub in ['all','out34','unasked','outUnasked']:
            for level in ['catalog','prior','optimistic']:
                key=view,sub,level;g=seen[key]
                summary.append(dict(view=view,scope=sub,level=level,triples=counts[key],species=len(subject[key]),genera=len(g),families=len({a for a,b in g})))
    log('leads',2,2)
    return dict(glossSupport=len(support),warning=len(warn),limits='Catalog baseline after family and scientific cue exclusions. Extra adds candidate aliases. Optimistic also allows direct glossary agreement still excluding contradictory components, names or glosses. Not an independent source grade. Unasked only relative to indexed histories. No spelling frequency control, human verification or outputs.'),[best[k][1]for k in sorted(best)],summary
if __name__=='__main__':stage36(Q36,supply36,SPEC36['supply'],[W36],['p4536_lexicon.py','p4535_aliases.py'])
