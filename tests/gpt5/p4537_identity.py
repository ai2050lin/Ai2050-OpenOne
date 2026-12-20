"""Why 23 P4534 entries do not join to the P4535 ledger. Preserve ambiguity, never merge by genus."""
import p4524_base
from p4537_labels import *
I37=R37/'identity'
def identity37(q,log):
    raw=readcsv16(M31);z={v['code']:v for v in readcsv16(L37)if v['in34']=='True'}
    lookup={v['taxon']:v for v in raw if v['code']not in z}
    c,names,alias=catalogue35();canon=inv.mat.canon
    records=defaultdict(list);other=defaultdict(list);matches=defaultdict(list)
    for i,r in parse35(inv.mat.USDA,'cp1252'):
        v=r['Scientific Name with Author'];s=inv.mat.binomial(v)
        if s not in lookup:continue
        if r['Symbol']==lookup[s]['code']and not r['Synonym Symbol']:records[s].append((i,v))
        else:other[s].append((i,r['Symbol'],bool(r['Synonym Symbol']),v))
    log('parse',1,3)
    for i,r in parse35(inv.p.F):
        s=r['standard_taxon_name_binominal'].strip()
        if s not in lookup:continue
        for k in ['GBIF','TRY','BIEN','eFloras']:
            field=k+'_FC'+(''if k=='eFloras'else '_frequent')
            x=inv.clean(r[field])
            if x:matches[s].append(['KO',i,k,x])
    for i,r in parse35(inv.nh.F):
        s=r['taxon'].strip();val=inv.clean(r['flower colour'])
        if s in lookup and val:matches[s].append(['NHM',i,'flower colour',val])
    log('direct',2,3)
    cases=[];counts=Counter()
    for s,v in sorted(lookup.items()):
        code=v['code'];eq=names[canon(s)];ok=code in c;lines=records[s]
        if not ok:
            why='authorCandidate'if len(lines)==1 and re.search(r'\bf\.',lines[0][1])and not re.search(r'\b(?:ssp|var|subsp|forma)\.|\bf\.\s+[a-z][a-z-]+\b',lines[0][1])else 'rankOrExcluded'
        elif eq!={code}:why='multipleCodes'
        elif c[code][0]!=s:why='nameChange'
        else:why='noDirect'
        labels={v0[-1]for v0 in matches[s]}
        counts[why]+=1
        cases.append(dict(code=code,taxon=s,family=v['family'],color=v['color'],cause=why,names=pack37(sorted(eq)),
            original=pack37(lines),alternatives=pack37(other[s]),records=pack37(matches[s]),direct=pack37(sorted(labels)),
            agrees=labels=={v['color']},conflict=bool(labels-{v['color']})))
    need(len(cases)==23,'coverage');log('identity',3,3)
    rows=[dict(reason=k,n=size,unanimous=sum(t['agrees']for t in cases if t['cause']==k),
              conflict=sum(t['conflict']for t in cases if t['cause']==k))for k,size in counts.items()]
    return dict(rule='Audit only. Direct KO and NHM records under the literal old name, no automatic admission. Inspect rank and name collisions. Missing record is not failure.',counts=dict(counts)),cases,rows
if __name__=='__main__':stage37(I37,identity37,'Reconcile identity gaps without model outputs.',[L37],['p4537_labels.py','p4535_sources.py'])
