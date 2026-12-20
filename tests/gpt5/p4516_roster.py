"""Recover archived aliases, explicit source checks and flower-only supplemental coverage."""
from p4516_base import *
extra=sorted((R15.parent/'plant_part_color_material_v1/upstream/data').glob('*/data.csv'))
raws=[*inv.nc.FILES,inv.mat.USDA]
hashes=['681cde95489cace012c7a4e93629223a83f69ce5ea9446da52086f056312d59f','d757a4d002eed6a26ebfb76d5720e7e1f24b8ab8b85097b6acbf7039910f0d76','6a736c5875a23e302b9fa0c8253a24211cec1e43564bfb737efdc1070d456b2f','2a08310dfc2fd33dd441e935ed169ab680bcea367e7bb5fb6c11d450d0c0d0bf']
def roster16(q,log):
    a,rows,_,_,_=bundle16();subjects={v['taxon']:j for j,v in enumerate(a)}
    need(len(extra)==6 and [file_sha(p) for p in raws]==hashes,'archives')
    traits=[];fieldCounts={}
    for n,path in enumerate(extra):
        counts=Counter()
        with path.open('r',encoding='utf-8-sig',newline='') as f:
            for i,v in enumerate(csv.DictReader(f),2):
                key=v.get('taxon_name',v.get('Taxon',''));k=v.get('trait_name',v.get('plant_trait',v.get('Character',''))).lower()
                if not key:continue
                counts['all']+=1
                isflower=bool(re.search(r'(flower|floral).*(colo[u]?r)|(colo[u]?r).*(flower|floral)',k))
                if isflower:counts['flowerColour']+=1
                if key in subjects:
                    counts['matchedName']+=1
                    if isflower:
                        traits.append(dict(taxon=key,table=path.parent.name,line=i,trait=k,entry=v))
                        counts['matchedFlower']+=1
                if key=='Cornus mas':counts['mas']+=1
        fieldCounts[path.parent.name]=dict(counts);log(path.parent.name,n+1,9)
    canon=inv.mat.canon
    index=defaultdict(set);alts=[];bycode={v['code']:j for j,v in enumerate(a)}
    with inv.mat.USDA.open(encoding='cp1252',errors='replace',newline='') as f:
        for i,x in enumerate(csv.DictReader(f),2):
            code=x['Symbol'];latin=x['Scientific Name with Author'];name=inv.mat.binomial(latin)
            for s in [name,x['Common Name']]:
                if s:index[canon(s)].add(code)
            if code in bycode and x['Synonym Symbol'] and name and not re.search(r'\b(subsp|ssp|var|forma|f)\.',latin):
                alts.append((bycode[code],name,'syn',str(i),x['Synonym Symbol']))
    log('USDA',7,9)
    sources={};refs={v['taxon']:v['code'] for v in ref15()}
    for path in inv.nc.FILES:
        with zipfile.ZipFile(path) as z:
            for rec in z.namelist():
                r=json.loads(z.read(rec));tax=r['taxon']
                for s in r.get('aliases',[]):index[canon(s)].add(refs.get(tax,tax))
                if tax not in subjects:continue
                match=r.get('gbif_match') or {}
                if r['state']!='accepted' or match.get('matchType')!='EXACT' or match.get('canonicalName')!=tax or match.get('status')!='ACCEPTED':continue
                d={k:r.get(k) for k in ['url','fields','aliases','english','page_sha256','vernacular_url']}
                sources[tax]=dict(record=rec,archive=path.parent.name,**d)
                for name in r.get('aliases',[]):
                    source=sorted({v['source'] for v in r.get('english',[]) if v['name'] and canon(v['name'])==canon(name) and v['source']})
                    alts.append((subjects[tax],name,'vern',rec,'|'.join(source)))
    log('archived',8,9)
    mas=sources['Cornus mas']
    need(mas['fields']['Flower Color']==['Gold/Yellow'] and all(x in mas['aliases'] for x in ['European Cornel','Cornelian Cherry Dogwood']),'mas')
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    def ids(s):return tok.encode(s,add_special_tokens=False).ids
    def bare(s):return set(ids(s))
    flags=Counter();extraRows=[];kept=set()
    for j,name,kind,line,source in sorted(alts):
        v=a[j];c=canon(name)
        if c in (canon(v['taxon']),canon(v['common'])):reason='same'
        elif not re.fullmatch("[A-Za-z][A-Za-z' -]{1,58}",name) or len(ids(name))>15:reason='format'
        elif index[c]!={v['code']}:reason='collision'
        elif kind=='vern' and not source:reason='no vernacular provenance'
        elif (inv.mat.cue(name if kind=='vern' else '',name if kind=='syn' else '') or set(c.split())&set(inv.HUES) or re.search('candida|cardinalis|indigo|a[u]?rantia|punice|sanguine|caesi|citrin|croce|carmine|ochroleuc|cerule|azure|maculat',name.lower())):reason='cue'
        elif (j,c) in kept:reason='duplicate'
        else:reason='ok';kept.add((j,c))
        flags[reason]+=1
        extraRows.append(dict(j=j,taxon=v['taxon'],code=v['code'],genus=v['genus'],family=v['family'],strict=v['strict'],
           name=name,kind=kind,line=line,source=source,status=reason,sharedTax=len(bare(name)&bare(v['taxon'])),
           sharedCommon=len(bare(name)&bare(v['common'])),tokens=len(ids(name)),sameGenus=name.split()[0]==v['genus']))
    ok=[r for r in extraRows if r['status']=='ok']
    def tall(sub):
        mask={r['j'] for r in sub}
        return dict(n=len(sub),subjects=len(mask),groups=caps15([a[j] for j in sorted(mask)]))
    coverage={k:tall([r for r in ok if test(r)]) for k,test in dict(all=lambda r:True,syn=lambda r:r['kind']=='syn',vern=lambda r:r['kind']=='vern',
      strict=lambda r:r['strict'],disjoint=lambda r:r['sharedTax']==r['sharedCommon']==0).items()}
    result=dict(traits=traits,fields=fieldCounts,archive=sources,flags=dict(flags),coverage=coverage,masExtra=[r for r in ok if r['taxon']=='Cornus mas'])
    print(fieldCounts,flags,coverage,flush=True)
    return result,extraRows,[dict(group=k,n=v['n'],species=v['subjects'],diff=v['groups']['diff'][0])for k,v in coverage.items()]
if __name__=='__main__':
    check_write(ROOT16,6*2**30)
    stage16(A16,roster16,dict(scope='All 616 P4515 mixed-genus plants. Preserve P4515 strict threshold and all label assignments. Search six other archived plant files for direct flower-color records, log coverage, never convert fruit, bracts or other traits. Do not double-count NCSU. No internet.',
       aliases='USDA binomial synonyms, skip marked ranks. Accepted exact archived GBIF/NCSU mapping and named vernacular source. Exclude normalized repeats, ambiguous USDA+archive mappings, color cues and long names, count shared tokens. These historical identities are not modern taxonomic proof. No pilot or independent holdout claim.',
       runtime='CPU <=900s, 100MiB. Preserve reference and alias exclusions. At least 20 strict different-color genera and 10 families needed for generalization.',
       sources={str(p.relative_to(R15.parent)):file_sha(p) for p in raws+extra}))
