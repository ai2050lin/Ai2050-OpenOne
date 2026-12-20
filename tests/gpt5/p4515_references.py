"""Rejoin the source count columns omitted in P4476 and check historical flower answers."""
from p4515_base import *
from p4511_names import NAMESPEC
SPEC=dict(question='Trace exact reference provenance, modal share and older coverage before any CUDA selection. P4476 retained most frequent labels but no denominators. P4497 counted both-organ eligibility. This analysis requires flowers only.',
 criteria='All 5653 accepted USDA cases. Separate different field count from different table count. Dominant = at least one GBIF/TRY/BIEN field with n>=10 and mode >=.80 AND strict majority in every counted field. Strict = dominant + >=2 fields + no other USDA symbol for normalized common name. No claim of independence, no averaging counts over sources. Uncounted fields never supply dominance. Keep exact collisions marked for exclusion. Report earlier history by wording and audit ties. Presence in previous materials is not model training exposure.',
 selection='Screen union of multi-field and dominant references independent of model answers, retaining ambiguous cases as diagnostics. P4477/78 NP frame x two names, re-use identical old right-aligned inputs only. No filter on outputs. At least 20 different-color genera in >=10 families with strict stable two-way facts for mechanism expansion. Also count strict same-color pairs. Descriptive floor only.',
 source=dict(pool=NAMESPEC['pool'],USDA=NAMESPEC['catalog'],KO='c160efd080ac560fc933f3b372e90584731be42b3b6d0c975ce9857615f6ebf2',
 README='86b911ebf79c9fa3626cac66f4ff7fc2b485b510b2dfdee2433c48aafa152ca7',NHM=inv.nh.SHA,NCSU='8e2019aafba78671df93aeb8c0fd2dc195f57d9f650cf029e8cdaaef4916ea19'))
def source15(log):
    root=inv.D;files15(root,['pool.json','counts.json'])
    paths=dict(pool=root/'pool.json',USDA=inv.mat.USDA,KO=inv.p.F,README=inv.p.F.parent/'README.txt',NCSU=inv.nc.D/'roster.json')
    for k,v in paths.items():need(file_sha(v)==SPEC['source'][k],k)
    inv.nh.check(inv.nh.F.read_bytes())
    data=read(paths['pool']);by={r['taxon']:r for r in data}
    need(len(by)==len(data)==5653,'pool')
    hits=defaultdict(set);usda={}
    with paths['USDA'].open(encoding='cp1252',errors='replace',newline='') as h:
        for i,r in enumerate(csv.DictReader(h),2):
            key=inv.mat.canon(r['Common Name'])
            if key:hits[key].add(r['Symbol'])
            if not r['Synonym Symbol']:usda[r['Symbol']]=(i,r['Common Name'],r['Family'],inv.mat.binomial(r['Scientific Name with Author']))
    log('usda',1,5)
    raw=defaultdict(dict);counts=defaultdict(dict);labels=defaultdict(dict)
    for key in ['KO','NHM']:
        with (inv.p.F if key=='KO' else inv.nh.F).open(encoding='utf-8-sig',newline='') as h:
            for line,r in enumerate(csv.DictReader(h),2):
                s=r['standard_taxon_name_binominal' if key=='KO' else 'taxon'].strip()
                if s not in by:continue
                need(key not in raw[s],'duplicate')
                if key=='NHM':
                    raw[s][key]=[line,r['wfo'],r['flower colour'],r['fruit colour']]
                    a=inv.clean(r['flower colour'])
                    if a:labels[s][key]=a
                else:
                    cols=['GBIF_FC_frequent','TRY_FC_frequent','BIEN_FC_frequent','eFloras_FC']
                    raw[s][key]=[line]+[r[c] for c in cols]
                    for c in cols:
                        if not inv.clean(r[c]):continue
                        labels[s][c]=inv.clean(r[c])
                        if c=='eFloras_FC':continue
                        m=int(r[c+'_n']);n=int(r[c.replace('frequent','all')+'_n'])
                        need(0<m<=n,'mode counts')
                        counts[s][c.split('_')[0]]=[m,n]
    for v in read(paths['NCSU']):
        s=v['taxon']
        if s in by and 'flower' in v and 'fruit' in v:
            raw[s]['NCSU']=[v['archive'],v['record'],v['page']];labels[s]['NCSU']='|'.join(v['flower'])
    log('sources',2,5)
    items=[];syn=set()
    for x in data:
        s=x['taxon'];code=x['code'];alias=inv.mat.canon(x['common'])
        need(usda[code]==(x['usda'],x['common'],x['family'],s) and code in hits[alias],'USDA')
        need(labels[s]==x['flower_sources'] and raw[s]==x['raw'] and set(labels[s].values())=={x['flower']},'source '+s)
        need(not syn.intersection(x['syn']),'aliases');syn.update(x['syn'])
        v=counts[s];many=len(labels[s])>=2
        tables=len({k if k in ['NCSU','NHM'] else 'KO' for k in labels[s]})
        weak=any(2*m<=n for m,n in v.values())
        strong=not weak and any(n>=10 and 5*m>=4*n for m,n in v.values())
        clash=sorted(hits[alias]-{code})
        items.append(dict(taxon=s,common=x['common'],family=x['family'],genus=x['genus'],code=code,gold=inv.HUES.index(x['flower']),
            sources=labels[s],counts=v,usda=x['usda'],raw=raw[s],clash=clash,weak=weak,dominant=strong,multi=many,cross=tables>=2,
            strict=bool(strong and many and not clash),screen=strong or many,previous=not x['new']))
    return items
def labels15(v):
    return dict(any=True,multi=v['multi'],cross=v['cross'],single=not v['multi'],weak=v['weak'],dominant=v['dominant'],strict=v['strict'],
        strictCross=v['strict'] and v['cross'],clash=bool(v['clash']),missing=not v['counts'],screen=v['screen'])
def caps15(vs):
    group=defaultdict(list)
    for v in vs:group[v['family'],v['genus']].append(v['gold'])
    def count(fn):
        a=[k for k,x in group.items()if fn(x)]
        return [len(a),len(set(k[0] for k in a))]
    return dict(n=len(vs),families=len({v['family']for v in vs}),diff=count(lambda x:len(set(x))>1),same=count(lambda x:len(set(x))<len(x)))
def analyze15(q,log):
    items=source15(log);lookup={v['taxon']:v for v in items};history=defaultdict(list)
    for tag in HIST15:
        d=olddir(tag);files15(d,['questions.json','pilot_base.npz','main_base.npz']);m=read(d/'questions.json')
        need(m['snapshot']==q['snapshot'] and m['design']==q['design'],'snapshot')
        for j in ['pilot','main']:
            r=[v for v in m['cases'] if v['stage']==j];s=np.load(d/(j+'_base.npz'))['scores'];y=winner15(s,q)
            need(len(r)==len(y),'align')
            for i,t in enumerate(r):
                if t['field']!='flower':continue
                v=lookup[t['taxon']]
                need(t['gold']==v['gold'] and t['family']==v['family'] and t['noun']==v[t['name']],'history')
                history[t['taxon']].append([tag,j,i,t['order'],t['name'],int(y[i]),bool(s[i,13]==s[i,14])])
    need(len(history)==812,'species')
    log('past',3,5);rows=[]
    for v in items:
        hs=history.get(v['taxon'],[]);v['past']=hs
        v['unasked']=not hs and not v['previous']
        rows.append(dict(case=v['code'],taxon=v['taxon'],common=v['common'],family=v['family'],reference=inv.HUES[v['gold']],
            sources=' '.join(sorted(v['sources'])),modal=' '.join(k+'='+str(a)+'/'+str(b) for k,(a,b) in v['counts'].items()),
            collision=' '.join(v['clash']),dominant=v['dominant'],strict=v['strict'],screen=v['screen'],unused=v['unasked'],
            questions=len(hs),correct=sum(x[5]==v['gold'] for x in hs),ties=sum(x[6] for x in hs)))
    stats=[];families=[]
    for label in labels15(items[0]):
        ref=[v for v in items if labels15(v)[label]]
        for exposure in ['all','unused','history']:
            a=[v for v in ref if exposure=='all' or (v['unasked'] if exposure=='unused' else v['past'])]
            cap=caps15(a)
            stats.append(dict(grade=label,scope=exposure,n=cap['n'],families=cap['families'],diff=cap['diff'][0],diffFamilies=cap['diff'][1],
                same=cap['same'][0],sameFamilies=cap['same'][1]))
    log('complete',5,5)
    return dict(items=items,stats=stats,prior=read(inv.D/'counts.json')),rows,stats
if __name__=='__main__':stage15(A15,analyze15,SPEC)
