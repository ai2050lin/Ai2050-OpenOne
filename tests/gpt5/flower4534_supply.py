"""P4534. Local metadata supply audit only. No external or sealed family sampling."""
import itertools
import p4524_base
from p4534_base import *
W34=R34/'supply'
H34='15c2fad5ccbb9b8af12f30699c86a7c47ef26e0b993e6e3479a445e2897820fe'
def supply34(q,log):
    need(file_sha(R34/'audit.json')==H34 and read(R34/'audit.json')['stages']['pairs']==check34(M34),'main')
    origin=check25(N25)
    prior=prev27()[0]
    used=readcsv16(M31);known={t['code']for t in used};family={t['family']for t in used}
    rows=[t for t in readcsv16(N25)if t['family']in prior and t['code']not in known]
    n=len(rows);rows=[t for t in rows if t['alias'].strip()==t['alias']and t['taxon'].strip()==t['taxon']]
    need(len(rows)==len({v['code']for v in rows}) and not known.intersection(v['code'] for v in rows),'history')
    toks=seqs27(rows);log('filter',1,2)
    groups={}
    for i,k in enumerate(rows):
        groups.setdefault((k['family'],k['genus']),[]).append(i)
    counts=[];summary=[]
    for grade in ['all','strong','cross','strict','strict_cross']:
        for alias in ['all','common']:
            keep={i for i,v in enumerate(rows)if v['disjoint']=='True' and (alias=='all'or v['kind']=='common')
                and (grade=='all'or all(v[a]=='True'for a in grade.split('_')))}
            groups0=[]
            for (fam,gen),idx in groups.items():
                pairs=[(i,j)for i,j in itertools.combinations([b for b in idx if b in keep],2)
                   if rows[i]['color']!=rows[j]['color'] and not (set(toks[i][0]+toks[j][0]) & set(toks[i][1]+toks[j][1]))]
                if not pairs:continue
                groups0.append((fam,gen,len(pairs),len({v for pair in pairs for v in pair})))
            for isnew in [False,True]:
                g=[v for v in groups0 if not isnew or v[0]not in family]
                summary.append(dict(grade=grade,alias=alias,unseenFamily=isnew,pairs=sum(v[2]for v in g),species=sum(v[3]for v in g),
                       genera=len(g),families=len({v[0]for v in g})))
            counts.append(dict(grade=grade,alias=alias,candidates=len(keep),outsideFamily=sum(rows[k]['family']not in family for k in keep)))
    log('total',2,2)
    return dict(main=H34,source=origin,n=n,trimmedExcluded=n-len(rows),priorFamilies=len(prior),usedFamilies=len(family),
        limit='Metadata ceiling only. Old P4525 roster inside P4527 previously seen families, excluding P4531 codes. Not new to all studies. Name token disjointness rechecked on standalone spellings only. Strict is dominant and multiple fields. Cross is multiple tables, not necessarily independent. No model answers, no alias validation or color adjudication.'),counts,summary
if __name__=='__main__':
    stage34(W34,supply34,'After main results, eligibility ceiling on local P4525 unused IDs within P4527 previously exposed families. Disjoint name tokens across views, different reference hue. Separate alternative names, strong and strict levels, multi-table evidence and remaining support outside P4531 families. No behavioral selection, no confirmation.',[M34],['p4534_audit.py','p4527_base.py','p4525_roster.py'])
    emit28(R34/'supply.json',dict(parent=H34,index=check34(W34)))
