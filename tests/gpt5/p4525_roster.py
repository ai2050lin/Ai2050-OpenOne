"""P4525. Extend the universe beyond P4476's common-name screen, only eligible new dual labels."""
from p4525_base import *
import zipfile

def roster25(q,log):
    canon=inv.mat.canon;tax={};syn=defaultdict(list);names=defaultdict(set);taxcodes=defaultdict(set)
    with inv.mat.USDA.open(encoding='cp1252',errors='replace',newline='')as f:
        for i,r in enumerate(csv.DictReader(f),2):
            c=r['Symbol'];s=r['Scientific Name with Author'];n=inv.mat.binomial(s);a=r['Common Name']
            for key in [n,a]:
                if key:names[canon(key)].add(c)
            if not n or re.search(r'\b(ssp|var|subsp|forma|f)\.|\s[×x]\s',s):continue
            if r['Synonym Symbol']:syn[c].append((n,i))
            elif r['Family']:
                tax[c]=(n,a,r['Family'],i);taxcodes[n].add(c)
    log('USDA',1,11)
    obs=defaultdict(lambda:defaultdict(list))
    def add(s,org,src,i,field,value,m=0,n=0):
        value=inv.clean(value)
        if value:obs[s][org].append([src,i,field,value,m,n])
    known=set(taxcodes)|{n for x in syn.values()for n,i in x}
    for path in inv.nc.FILES:
        with zipfile.ZipFile(path)as z:
            for rec in z.namelist():
                u=json.loads(z.read(rec));s=u['taxon'];match=u.get('gbif_match')or {}
                for name in u.get('aliases',[]):names[canon(name)].update(taxcodes.get(s)or {s})
                if not (s in known and u['state']=='accepted' and match.get('matchType')=='EXACT' and match.get('status')=='ACCEPTED' and match.get('canonicalName')==s):continue
                for k in ('flower','fruit'):
                    for val in u['fields'].get(k.title()+' Color',[]):add(s,k,'NCSU',path.parent.name+'/'+rec,val,inv.nc.M.get(val,'unsupported'))
    log('NCSU',2,11)
    with inv.p.F.open(encoding='utf-8-sig',newline='')as f:
        for i,r in enumerate(csv.DictReader(f),2):
            s=r['standard_taxon_name_binominal'].strip()
            if s not in known:continue
            for col in ('GBIF','BIEN','TRY','eFloras'):
                k=col+'_FC'+(''if col=='eFloras'else '_frequent')
                val=inv.clean(r[k])
                if not val:continue
                a,b=(0,0)if col=='eFloras'else (int(r[k+'_n']),int(r[col+'_FC_all_n']))
                need((a==b==0 and col=='eFloras') or 0<a<=b,'counts');add(s,'flower','KO',i,col,val,a,b)
    log('KO',3,11)
    with inv.nh.F.open(encoding='utf-8-sig',newline='')as f:
        for i,r in enumerate(csv.DictReader(f),2):
            s=r['taxon'].strip()
            if s in known:
                for k in ('flower','fruit'):add(s,k,'NHM',i,k,r[k+' colour'])
    log('NHM',4,11)
    for j,path in enumerate(roster16mod.extra):
        with path.open(encoding='utf-8-sig',newline='')as f:
            for i,r in enumerate(csv.DictReader(f),2):
                val=field25(r,path.parent.name)
                if not val:continue
                s,k,raw,v,ref,skip=val
                if s in known and not skip:add(s,k,path.parent.name,i,raw,v)
        log(path.parent.name,5+j,11)
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'));tmps=templates25()
    used,seen=history25();prior={v['code']for v in ref15()};families={v['family']for v in ref15()if v['screen']}
    def identity(name,common=False):
        if not re.fullmatch("[A-Za-z][A-Za-z' -]{1,58}",name):return ()
        if inv.mat.cue(name if common else '', ''if common else name) or set(canon(name).split())&set(inv.HUES):return ()
        if not common and re.search('candida|cardinalis|indigo|a[u]?rantia|punice|sanguine|caesi|citrin|croce|carmine|ochroleuc|cerule|azure|maculat',name.lower()):return ()
        seq=tok.encode(name,add_special_tokens=False).ids
        if len(seq)>15:return ()
        if canon(name)in seen or any(tmp['text'].replace(tmp['taxon'],name)in used for tmp in tmps):return ()
        return tuple(seq)
    def hue(src):
        labels={x[3] for x in src}
        return next(iter(labels)) if len(labels)==1 and labels<=set(inv.HUES) else ''
    tally=Counter();rows=[]
    for c,(s,a,family,i) in sorted(tax.items()):
        rec=obs[s]['flower'];y=hue(rec)
        if not y or any(w[5] and 2*w[4]<=w[5] for w in rec):tally['ambiguousOrMissing']+=1;continue
        if names[canon(s)]!={c}:tally['taxonConflict']+=1;continue
        seq=identity(s)
        if not seq:tally['taxonCueOrPrevious']+=1;continue
        options=[]
        for alias,line in [(a,i),*syn[c]]:
            if not alias or names[canon(alias)]!={c} or canon(alias)==canon(s):continue
            common=line==i
            if common and set(canon(alias).split())&set(canon(s).split()):continue
            az=identity(alias,common)
            if not az:continue
            evidence=[] if common else obs[alias]['flower']
            if evidence and hue(evidence)!=y:continue
            options.append((bool(set(seq)&set(az)),not common,not bool(evidence),seq[-1]==az[-1],digest([4525,c,alias]),alias,line,evidence))
        if not options:tally['noAlternative']+=1;continue
        overlap,latin,_,terminal,_,alias,line,alt=min(options)
        tables=len({v[0] for v in rec});fields=len({(v[0],v[2])for v in rec});counts=[(w[4],w[5])for w in rec if w[5]]
        dominant=any(n>=10 and 5*k>=4*n for k,n in counts);multi=fields>=2
        support=dominant or multi
        moderate=any(n>=3 and 4*k>=3*n for k,n in counts)or any(w[5]==0 for w in rec)
        fruit=obs[s]['fruit'];fr=hue(fruit)
        rows.append(dict(code=c,taxon=s,genus=s.split()[0],family=family,alias=alias,kind='syn'if latin else 'common',acceptedLine=i,aliasLine=line,
            color=y,disjoint=not overlap,sameLast=terminal,dominant=dominant,multi=multi,cross=tables>1,strong=support,
            moderate=moderate or support,strict=dominant and multi,otherTableName=bool(alt),outside5653=c not in prior,newFamily=family not in families,
            fruit=fr,fruitTables=len({x[0]for x in fruit}),bothOrgans=bool(fr and fr!=y and tables>1 and len({x[0]for x in fruit})>1),
            evidence=json.dumps([rec,alt,fruit],ensure_ascii=False,separators=(',',':'))))
    log('eligibility',11,11)
    need(len({canon(v[k])for v in rows for k in ('taxon','alias')})==2*len(rows),'identity')
    summary=[]
    for key in ['all','strong','moderate','strict','cross','otherTableName','outside5653','newFamily','bothOrgans']:
        for view in ['all','disjoint','common','syn','rare']:
            z=[v for v in rows if (key=='all'or v[key]) and (view=='all'or view==v['kind']or view=='disjoint'and v['disjoint']or view=='rare'and v['color']not in ['white','yellow'])]
            summary.append(dict(group=key,subset=view,**stats25(z)))
    return dict(rejected=dict(tally),accepted=len(rows),catalog=len(tax),summary=summary[::5],source={k.relative_to(R15.parent).as_posix():file_sha(k) for k in [*roster16mod.raws,*roster16mod.extra,inv.p.F,inv.nh.F]},
        limit='Basic label agreement only. KO sources may overlap. No inference about maturity. Historical scientific synonyms may be uncommon. Strong = multiple fields or >=80% mode n>=10; strict = both. Moderate adds >=75% n>=3 or at least one direct uncounted field. New family vs original 2055 only.'),rows,summary

if __name__=='__main__':
    stage25(N25,roster25,'Rebuild from all local USDA target rows including plants without unique English common names, which were excluded in P4476. Exclude previous labels (DG, OD, D16, RD, D21, D24) and templates 2,4. Resolve names and direct species-level references, require a second name on the same symbol. Prioritize no overlap then common then attested alternative then different terminal. No model scores. Count all contrast support before selecting pairs.')
