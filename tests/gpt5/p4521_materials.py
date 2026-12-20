"""Rejoin archived direct organ traits with the full P4515 source panel, before considering any use."""
import re
from p4521_base import *
from plant_organ_color import field as field21
def material21(q,log):
    files15(inv.D,['pool.json'])
    v=read(A16/'offline_plan.json')['spec']['sources']
    need(len(extra)==6 and all(file_sha(x)==v[str(x.relative_to(R15.parent))]for x in extra),'trait provenance')
    pool=read(inv.D/'pool.json');lookup={u['taxon']:u for u in pool}
    old=ref15()
    need(len(lookup)==len(old)==5653 and [s['taxon'] for s in old]==list(lookup),'subjects')
    evidence=defaultdict(lambda:defaultdict(list));covered=Counter();reasons=Counter()
    for n,path in enumerate(extra):
        table=path.parent.name
        with path.open(encoding='utf-8-sig',newline='')as stream:
            for i,r in enumerate(csv.DictReader(stream),2):
                rec=field21(r,table)
                if not rec:continue
                taxon,organ,raw,value,ref,skip=rec
                if taxon not in lookup:continue
                covered[table+'_'+organ]+=1
                if skip:
                    reasons[skip]+=1;continue
                if not re.fullmatch('[A-Z][a-z]+ [a-z][a-z-]+',taxon):
                    reasons['binomial']+=1;continue
                value=inv.clean(value)
                if not value:continue
                evidence[taxon][organ].append([table,i,raw,value,ref,r.get('flora_value','')])
        log(table,n+1,7)
    m,z,f,p,h,tr,te=data21()
    names={s['taxon']:j for j,s in enumerate(m['a'])};seen={s['family']for s in m['a']}
    oldscreen={s['family']for s in old if s['screen']}
    rows=[];summary=[]
    for r,u in zip(old,pool):
        taxon=u['taxon'];j=names.get(taxon)
        def merge(organ,add):
            src0=u[organ+'_sources']
            sources={key if key in ['NHM','NCSU']else 'KO' for key in src0}
            values=set(src0.values())
            if add:
                for k,i,raw,color,ref,orig in evidence[taxon][organ]:
                    sources.add(k);values.add(color)
            ok=len(values)==1 and values<=set(inv.HUES)
            return (next(iter(values)) if ok else ''),len(sources),'|'.join(sorted(sources)),len(values)>0 and not ok
        base,nb,_,_=merge('fruit',False)
        ff,nf,fs,bad=merge('flower',True);fr,nr,rs,damaged=merge('fruit',True)
        need(base==u['fruit'] and inv.HUES[r['gold']]==u['flower'],'original')
        clean=not r['clash'] and bool(ff)
        ready=clean and bool(fr) and ff!=fr
        two=ready and nf>=2 and nr>=2
        rows.append(dict(taxon=taxon,code=u['code'],family=u['family'],genus=u['genus'],common=u['common'],
            scope='evaluation' if j in te else 'discovery' if j in tr else 'outside616',outside56=u['family']not in seen,
            outsideScreenFamilies=u['family']not in oldscreen,strict=r['strict'],clash=bool(r['clash']),oldFlower=u['flower'],
            oldFruit=base,oldFruitTables=nb,flower=ff,fruit=fr,flowerTables=fs,fruitTables=rs,flowerConflict=bad,fruitConflict=damaged,
            extraFlower=len(evidence[taxon]['flower']),extraFruit=len(evidence[taxon]['fruit']),newFruit=bool(fr and not base),
            addSecond=bool(fr and nr>=2 and nb<2),usable=ready,corroborated=two,strictCorroborated=two and r['strict'],
            sources=json.dumps(evidence[taxon],ensure_ascii=False,sort_keys=True,separators=(',',':'))))
    for scope,test in [('pool',lambda r:True),('evaluation',lambda r:r['scope']=='evaluation'),('all616',lambda r:r['scope']!='outside616'),
             ('outside56',lambda r:r['outside56']),('outsideScreenFamilies',lambda r:r['outsideScreenFamilies'])]:
        active=[r for r in rows if test(r)]
        for grade,accept in [('oldFruit',lambda r:r['oldFruit']),('fruit',lambda r:r['fruit']),('newFruit',lambda r:r['newFruit']),
           ('addSecond',lambda r:r['addSecond']),('lostFruit',lambda r:r['oldFruit']and not r['fruit']),('lostFlower',lambda r:r['flowerConflict']),
           ('usable',lambda r:r['usable']),('corroborated',lambda r:r['corroborated']),('strictCorroborated',lambda r:r['strictCorroborated'])]:
            found=[r for r in active if accept(r)];groups=Counter((r['family'],r['genus'],r['flower'])for r in found)
            good={g[:2]for g,n in groups.items()if n>=2 and g[2]}
            summary.append(dict(scope=scope,grade=grade,total=len(active),n=len(found),families=len({r['family']for r in found}),
              genera=len({(r['family'],r['genus'])for r in found}),sameFlowerGenera=len(good),sameFlowerFamilies=len({g[0]for g in good}),
              sameFlowerPairs=sum(n*(n-1)//2 for g,n in groups.items()if g[2])))
    return dict(coverage=dict(covered),skip=dict(reasons),limit='Exact-name leads. Different source tables may reuse observations. No maturity, surface or independent-source assertion. Do not overwrite the original flower reference or count fruit as confirmed.'),rows,summary
if __name__=='__main__':
    stage21(M21,material21,'Merge 6 local AusTraits tables via the archived organ parser, exact taxon, source rows, no inferred values, no seed or sub-organ substitution. All nonempty basic labels must agree, complex or disagreeing records disqualify. Count underlying table once, collapse 4 KO fields. Keep P4515 strict unchanged. Report two tables per organ, distinct flower vs fruit, no USDA common collision. Need >=20 same-flower genera in >=10 families plus maturity and manual identity review for later independent validation. No model filter. Outside56/outsideScreenFamilies only relative to those specific source panels.',code=['plant_organ_color.py','p4516_roster.py'],assets=[*extra,inv.D/'pool.json'])
