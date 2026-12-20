"""All eligible group memberships, rather than the previous first witness per genus."""
import p4524_base
from p4538_base import *
import itertools
def groups38(q,log):
    seen,source=histories35();prior=readcsv16(M31);family={r['family']for r in prior}
    old={v['code']for v in prior}
    canon=inv.mat.canon;tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    pool=defaultdict(lambda:defaultdict(list));cases=[];rows=[]
    for v in readcsv16(U37):
        c=v['code'];w=v['taxon'];labels=int(v['explicit'])
        if not labels or v['allowed']!='True'or c in old or canon(w)in seen:continue
        a=safe35(tok,w);aliases=json.loads(v['aliases'])
        if not a or not aliases or any(canon(z[0])in seen for z in aliases):continue
        eligible={}
        for x,k,line in aliases:
            b=safe35(tok,x,k!='syn')
            if not b or set(canon(w).split())&set(canon(x).split())or set(a)&set(b):continue
            eligible.setdefault(canon(x),(x,k,str(line),set(b)))
        if eligible:pool[v['family'],v['genus']][labels].append((c,set(a),list(eligible.values())))
    log('historical filter',1,2)
    for r in [1,2]:
        n=2+r;names=set();gs=set()
        for (f,g),by in sorted(pool.items()):
            for c,d in itertools.permutations(sorted(by),2):
                if c&d or (r==2 and c>d)or len(by[c])<2 or len(by[d])<r:continue
                for first in itertools.combinations(by[c],2):
                    for second in itertools.combinations(by[d],r):
                        cand=first+second;union=set.union(*(v[1]for v in cand))
                        opts=[[s[:3]for s in v[2]if not union&s[3]]for v in cand]
                        ways=[z for z in itertools.product(*opts)if len({canon(t[0])for t in z})==n]
                        if not ways:continue
                        codes=[z[0]for z in cand]
                        cases.append(dict(n=n,family=f,genus=g,out=f not in family,c=c,d=d,codes=pack37(codes),ways=pack37(ways)))
                        names.update(codes);gs.add((f,g))
        expected={ (v['family'],v['genus'])for v in readcsv16(F37,'cases.csv')if v['view']=='fresh'and v['level']=='explicit'and v['mode']==f'2+{r}'}
        need(gs==expected,'prior witness')
        rows.append(dict(n=n,groups=sum(v['n']==n for v in cases),familyOutside=sum(v['n']==n and v['out'] for v in cases),
              species=len(names),genera=len(gs),families=len({x[0]for x in gs})))
    log('eligible groups',2,2)
    return dict(rule=SPEC38['sources'],history=source,scope='P4537 explicit and fresh. No color answer selection. Independent sources not established. Repeated species and aliases counted separately from genus and family.'),cases,rows
if __name__=='__main__':stage38(M38,groups38,SPEC38['sources'],[],['p4537_revised.py','p4537_repair.py','p4535_aliases.py'])
