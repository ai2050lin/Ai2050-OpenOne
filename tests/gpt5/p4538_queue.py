"""A compact follow-up list for all 27 genera. Prioritization without old model outcomes."""
import p4524_base
from p4538_base import *
Q38=R38/'queue'
QUEUE38=dict(rule='For every genus and panel size: minimize number of disputed components/synonyms, number without clean two-table support, then missing clean majority counts. Break ties by codes. Expose any ties, all three deficits, species, name options and direct rows. No selection by model answers. A row without a flower observation cannot supply independent evidence. All proposals require manual check of regional and temporal relevance, stage, cultivars and source lineage. No release.')
def queue38(q,log):
    src={r['code']:r for r in readcsv16(S38)}
    by=defaultdict(list)
    for v in readcsv16(M38):
        group=json.loads(v['codes'])
        cost=tuple(sum(src[t][k]!='True'for t in group)for k in ['clean','two','counts'])
        by[int(v['n']),v['family'],v['genus']].append((cost,v['codes'],v))
    cases=[];rows=[]
    for (n,f,g),V in sorted(by.items()):
        cost,codes,v=min(V,key=lambda a:a[:2]);group=json.loads(codes)
        def missing(key):return ' '.join(t for t in group if src[t][key]!='True')
        cases.append(dict(n=n,family=f,genus=g,out=v['out'],alternatives=len(V),tied=sum(u[0]==cost for u in V),
            morphology=cost[0],second=cost[1],majority=cost[2],checkParts=missing('clean'),checkTwo=missing('two'),
            checkCount=missing('counts'),codes=codes,ways=v['ways'],names=pack37([src[t]['taxon']for t in group]),
            hues=pack37([src[t]['hues']for t in group]),records=pack37([json.loads(src[t]['fields']) for t in group])))
    for n in [3,4]:
        for scope in ['all','clean','unseenFamily']:
            u=[v for v in cases if v['n']==n and (scope=='all' or scope=='clean'and not v['morphology'] or scope=='unseenFamily'and v['out']=='True')]
            rows.append(dict(n=n,scope=scope,genera=len(u),families=len({v['family']for v in u}),slots=n*len(u),
                **{k:sum(v[k]for v in u)for k in ['morphology','second','majority']}))
    log('queue',len(cases),len(cases))
    return dict(spec=QUEUE38,release=False),cases,rows
if __name__=='__main__':stage38(Q38,queue38,QUEUE38,[S38,M38],['p4538_sources.py','p4538_register.py'])
