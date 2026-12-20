"""Build auditable candidate triples, two same hue plus another hue. No model scores."""
import p4524_base
from p4535_aliases import *
RACK35=R35/'triples'
SPEC_TRIO='Metadata only, post hoc design for next round. All same genus triples with two equal and one distinct reference. Require disjoint union of all scientific and all three alternate token sets, distinct names. Match aliases exactly to prior eligibility. Deterministic exemplar per genus by source tier then strength then token-length spread then digest. Output lead list for source review, not adjudicated data. Paired views scored on 3x2x2; each genus counts once, not each combination. NewDual requires fresh labels for all three.'
def trios35(q,log):
    r=readcsv16(A35);p=panel28(A35)['pairs']
    names=[json.loads(x['aliases'])for x in r]
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    ids=[set(safe35(tok,x['taxon']))for x in r]
    groups=defaultdict(set)
    for i,j,d,h,c,f in p:
        if h:groups[int(i)].add(int(j));groups[int(j)].add(int(i))
    counts=Counter();people=defaultdict(set);gens=defaultdict(set);by={};raw=0
    for a in sorted(groups):
        for b in sorted(groups[a]):
            if b<=a or r[b]['color']!=r[a]['color']:continue
            for c in sorted(groups[a]&groups[b]):
                if r[c]['color']==r[a]['color']:continue
                unit=(a,b,c);base=ids[a]|ids[b]|ids[c];opts=[]
                for u in unit:
                    opts.append([v for v in names[u]if not base.intersection(v[4])])
                if not all(opts):continue
                raw+=1;fam=r[a]['family'];gen=(fam,r[a]['genus'])
                cross=sum(r[u]['conservative']=='True'for u in unit)
                strong=sum(r[u]['strong']=='True'for u in unit)
                grades=['any']+(['strong']if strong==3 else [])+(['conservative']if cross==3 else [])
                flags=['all']+(['out34']if r[a]['out34']=='True'else [])
                if all(any(x[3]for x in z)for z in opts):flags+=['newDual']+(['newOut34']if 'out34'in flags else [])
                for key in flags:
                    for grade in grades:
                        block=key,grade
                        counts[block]+=1;people[block].update(unit);gens[block].add(gen)
                    pick=[min([x for x in z if not key.startswith('new')or x[3]],key=lambda x:(x[1]=='syn',len(x[4]),x[0]))for z in opts]
                    need(len({inv.mat.canon(x[0])for x in pick})==3,'unique')
                    lengths=[len(x[4])for x in pick]
                    score=(-cross,-strong,max(lengths)-min(lengths),digest([4535,*[r[v]['code'] for v in unit]]))
                    if (key,gen)in by and score>=by[key,gen][0]:continue
                    record=dict(scope=key,family=fam,genus=gen[1],matching=r[a]['color'],contrast=r[c]['color'],conservative=cross,strong=strong)
                    for name,j,opt in zip('ABC',unit,pick):
                        record.update({name:r[j]['code'],name+'Taxon':r[j]['taxon'],name+'Alias':opt[0],name+'Kind':opt[1],name+'Line':opt[2]})
                    by[key,gen]=(score,record)
    log('triples',raw,raw)
    rows=[]
    for key in ['all','out34','newDual','newOut34']:
        for grade in ['any','strong','conservative']:
            k=key,grade;G=gens[k]
            rows.append(dict(scope=key,grade=grade,triples=counts[k],species=len(people[k]),genera=len(G),families=len({x[0]for x in G})))
    return dict(details=SPEC_TRIO,warning='Each genus has one representative per scope only. Different scopes overlap. No independent source, frequency or phase claim.'),[by[k][1]for k in sorted(by)],rows
if __name__=='__main__':stage35(RACK35,trios35,SPEC_TRIO,[U35,A35],['p4535_aliases.py','p4535_sources.py'])
