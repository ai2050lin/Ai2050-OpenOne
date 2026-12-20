"""New aliases linked by USDA symbols, without opening any new answers."""
from p4524_base import *

def roster24(q,log):
    items,qs,rows,ids,z,m,f,tr,te,lookup,extra,tok=prefix24(q)
    used=set()
    for p in (DG,OD,D16,RD,D21):
        for row in read(p/'questions.json'):used.add(tuple(row['ids']))
    used.update(tuple(r['ids']) for r in read(OD/'pilot.json'))
    norm=inv.mat.canon;bank=defaultdict(set);alts=[]
    lookup0={v['code']:j for j,v in enumerate(items)}
    allowed=set(extra+ids)
    families={items[i]['family']for i in [*lookup,*ids]}
    with inv.mat.USDA.open(encoding='cp1252',errors='replace',newline='')as inp:
        for line,x in enumerate(csv.DictReader(inp),2):
            code=x['Symbol'];raw=x['Scientific Name with Author'];name=inv.mat.binomial(raw)
            for key in [name,x['Common Name']]:
                if key:bank[norm(key)].add(code)
            if name and x['Synonym Symbol'] and code in lookup0 and lookup0[code]in allowed and not re.search(r'\b(ssp|var|subsp|forma|f)\.',raw):
                alts.append((lookup0[code],name,line,x['Synonym Symbol']))
    log('USDA',1,4)
    for path in inv.nc.FILES:
        with roster16mod.zipfile.ZipFile(path)as z0:
            for file in z0.namelist():
                rec=json.loads(z0.read(file));tax=rec['taxon']
                for n in rec.get('aliases',[]):bank[norm(n)].add(tax)
    log('NCSU collisions',2,4)
    mat={v['code']:v for v in readcsv16(M21)}
    known={norm(v[k])for v in items for k in ('taxon','common')}
    frames=read(OD/'questions.json')
    kept=set();cases=[]
    for j,name,line,symbol in alts:
        v=items[j];t=mat[v['code']]
        seq=tok.encode(name,add_special_tokens=False).ids
        s0,s1=[seq24(qs[4*j+k])for k in [0,1]]
        shared=set(seq)&set(s0+s1)
        key=norm(name);nameIds=[tuple(tok.encode(tmp['text'].replace(tmp['taxon'],name),add_special_tokens=False).ids) for tmp in [qs[2],frames[4]]]
        why='ok'
        if key in known or key in kept:why='known'
        elif bank[key]!={v['code']}:why='collision'
        elif inv.mat.cue('',name)or set(key.split())&set(inv.HUES)or re.search('candida|cardinalis|indigo|a[u]?rantia|punice|sanguine|caesi|citrin|croce|carmine|ochroleuc|cerule|azure|maculat',name.lower()):why='cue'
        elif not t['flower']or t['flowerConflict']=='True' or t['clash']=='True':why='conflict'
        elif len(seq)>15 or max(map(len,nameIds))>=64:why='long'
        elif any(u in used for u in nameIds):why='prior'
        else:kept.add(key)
        cases.append(dict(i=j,code=v['code'],taxon=v['taxon'],common=v['common'],family=v['family'],genus=v['genus'],
            synonym=name,line=line,symbol=symbol,shared=len(shared),disjoint=not shared,
            sameLast=seq[-1]in [s0[-1],s1[-1]],sameEpithet=name.split()[-1]==v['taxon'].split()[-1],newFamily=v['family']not in families,
            color=t['flower'],strict=v['strict'],target64=j in ids,decision=why,selected=False))
    log('names',3,4)
    choices={}
    for r in sorted(cases,key=lambda r:(not r['disjoint'],r['sameLast'],digest([4524,r['code'],r['synonym']]))):
        if r['decision']=='ok':choices.setdefault(r['i'],r)
    ranked=sorted(choices.values(),key=lambda r:(not r['disjoint'],not r['target64'],digest([4524,r['code']])))
    for r in ranked[:480]:r['selected']=True
    def counts(sub):
        return dict(n=len(sub),genera=len({(v['family'],v['genus'])for v in sub}),families=len({v['family'] for v in sub}),colors=dict(Counter(v['color'] for v in sub)))
    summary=[]
    for label,pick in [('all',lambda v:True),('newFamily',lambda v:v['newFamily']),('disjoint',lambda v:v['disjoint']),('both',lambda v:v['disjoint']and v['newFamily']),('anchor64',lambda v:v['target64']),('strict',lambda v:v['strict'])]:
        summary.append(dict(group=label,**counts([u for u in ranked[:480]if pick(u)])))
    ok=summary[0]['families']>=10 and summary[0]['genera']>=20 and summary[2]['n']>=10
    return dict(counts=dict(Counter(v['decision']for v in cases)),subjects=len(ranked),selected=len(ranked[:480]),groups=summary,gate=ok,
        hashes=roster16mod.hashes,limits='Exact USDA same symbol only. Archive collisions checked; no global taxonomic or independent maturity guarantee. All names checked against reused right-padded materials, not pretraining. Outside family means outside prior 616+64 only.'),cases,summary
if __name__=='__main__':
    stage24(N24,roster24,'Unseen supplemental USDA synonym rows on 2055 minus 616, no naming collision, prior or color cue. One per species, prefer zero overlap, then differing final ID, then deterministic hash. At most 480, disjoint then previously fixed 64 then hash. If 20 genera, 10 families and >=10 disjoint names, allow two new natural frames per synonym. Same P4515/16 tokenization and templates.',code=['p4516_roster.py'])
