"""Raw flower provenance of every candidate species in P4537 2+1 / 2+2. No use of held outputs."""
import p4524_base
from p4538_register import *
import zipfile
SOURCE38=dict(rule=SPEC38['sources'],detail='Inspect exact accepted species and linked unambiguous species-level synonyms. Check source presence versus an actual nonempty flower field. Separate whole direct, perianth parts (petal, labellum, corolla and calyx) and contextual flags (bracts or pollen). Conflict with a part warns, never supplies a different flower label. Record geographic and stage metadata only where present. Preserve all groups, not only first by genus. KO columns are one table. A second table is not certified independence. Any support in a lexical gloss does not count as a botanical record.')
def source38(q,log):
    sets=readcsv16(M38);codes={t for v in sets for t in json.loads(v['codes'])}
    src={v['code']:v for v in readcsv16(U37)if v['code']in codes}
    by={v['taxon']:c for c,v in src.items()}
    synonyms={t:c for c,v in src.items()for t,k,i in json.loads(v['aliases'])if k=='syn'}
    need(not set(by)&set(synonyms)and len(by)==len(codes),'coding')
    look={**synonyms,**by};found=defaultdict(list);parts=defaultdict(list);other=defaultdict(list);context=defaultdict(list)
    isdata=lambda s:s.strip().lower()not in ('','na','nan','none','-','null')
    for i,r in parse35(inv.p.F):
        name=r['standard_taxon_name_binominal'].strip()
        if name not in look:continue
        fields=[k for k in ['GBIF','BIEN','TRY','eFloras']if inv.clean(r[k+'_FC'+(''if k=='eFloras'else '_frequent')])]
        found[name].append(['KO',i,fields])
    for i,r in parse35(inv.nh.F):
        name=r['taxon'].strip()
        if name not in look:continue
        found[name].append(['NHM',i,[inv.clean(r['flower colour'])]if inv.clean(r['flower colour'])else []])
        for key in ['petal','corolla','calyx','labellum','bract','bracteole','pollen']:
            val=inv.clean(r[key+' colour'])
            if val:(parts if key in ['petal','corolla','calyx','labellum']else other)[name].append([i,key,val])
    log('KO and NHM',1,4)
    for p in inv.nc.FILES:
        with zipfile.ZipFile(p) as z:
            for k in z.namelist():
                v=json.loads(z.read(k));name=v['taxon']
                if name in look:found[name].append(['NCSU',p.parent.name+'/'+k,v['fields'].get('Flower Color',[])])
    for i,r in parse35(inv.mat.SOURCE/'plants.csv'):
        name=inv.mat.binomial(r['scientific_name'])
        if name not in look or r['rank']!='Species':continue
        val=inv.clean(r['Flower Color'])
        found[name].append(['USDA',i,[val]if val else []])
        if val and isdata(r['Bloom Period']):context[name].append(['USDA',i,'period',r['Bloom Period']])
    for path in roster16mod.extra:
        tab=path.parent.name
        for i,r in parse35(path):
            t=field25(r,tab)
            if not t or t[0]not in look or t[1]!='flower':continue
            name=t[0];found[name].append([tab,i,[t[3]]if isdata(t[3])and not t[-1]else []])
            for k in ['taxon_distribution','Notes','notes']:
                if isdata(r.get(k,'')):context[name].append([tab,i,k,digest(r[k])])
    log('other tables',2,4)
    need(file_sha(WN36/'wordnet.zip')==WNZIP,'dictionary')
    lex=defaultdict(list)
    with zipfile.ZipFile(WN36/'wordnet.zip')as z:
        for line in z.read('wordnet/data.noun').decode().splitlines():
            if not line or not line[0].isdigit():continue
            a=line.split(' | ',1)[0].split()
            if a[1]!='20':continue
            for name in a[4:4+int(a[3],16)*2:2]:
                t=name.replace('_',' ')
                if t in look:lex[t].append(a[0])
    log('exact WordNet sense IDs',3,4)
    cases=[];rows=[];ind={}
    for c,v in sorted(src.items()):
        name=v['taxon'];label=int(v['explicit']);ev=json.loads(v['evidence']);aliases=json.loads(v['aliases'])
        syn=[t for t,k,i in aliases if k=='syn']
        tables={t[0]for t in ev}
        need(tables<={v0[0]for v0 in found[name]if v0[2]},'direct field')
        conflict=any(not parse37(v0)or parse37(v0)&~label for _,_,v0 in parts[name])
        conflictSyn=any(not parse37(v0)or parse37(v0)&~label or n and 2*a<=n for seq in json.loads(v['synonyms']).values()for t,j,p0,v0,a,n in seq)
        strong=any(b>=10 and 5*a>=4*b for *_,a,b in ev)
        clean=not conflict and not conflictSyn
        ind[c]=dict(eligible=True,clean=bool(clean),counts=bool(clean and strong),two=bool(int(v['two']) and clean))
        cases.append(dict(code=c,taxon=name,genus=v['genus'],family=v['family'],hues=hues37(label),added=v['added'],tables='|'.join(sorted(tables)),
            fields=pack37(ev),rows=pack37(found[name]),components=pack37(parts[name]),adjacent=pack37(other[name]),context=pack37(context[name]),
            aliases=v['aliases'],synRows=pack37({t:found[t]for t in syn}),lex=pack37({t:lex[t]for t in [name]+syn if lex[t]}),
            componentConflict=bool(conflict),synConflict=bool(conflictSyn),**ind[c]))
    for n in [3,4]:
        for out in [False,True]:
            for tier in ['eligible','clean','counts','two']:
                sub=[v for v in sets if int(v['n'])==n and(not out or v['out']=='True')and all(ind[c][tier] for c in json.loads(v['codes']))]
                rows.append(dict(n=n,outside=out,rule=tier,groups=len(sub),species=len({c for v in sub for c in json.loads(v['codes'])}),
                     genera=len({(v['family'],v['genus'])for v in sub}),families=len({v['family']for v in sub})))
    log('component screen',4,4)
    return dict(rule=SOURCE38,sources=paths35(),lex=WNZIP,subjects=len(cases),componentFlags=sum(v['componentConflict']for v in cases),
        gate=all(v['genera']>=20 and v['families']>=10 for v in rows if v['outside']and v['rule']=='two'),
        limit='No evidence of independent plant observations from archive field presence alone. Blank floral fields do not count. Known material only, no held answers or names.'),cases,rows
if __name__=='__main__':stage38(S38,source38,SOURCE38,[M38],['p4538_register.py','p4537_labels.py','p4535_sources.py','p4536_lexicon.py','plant_organ_color.py'])
