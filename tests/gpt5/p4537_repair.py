"""A separate sensitivity register. Recover species binomials lost through rank stripping and author suffixes."""
import p4524_base
from p4537_identity import *
import zipfile
U37=R37/'repair'
FIX37=dict(question='After the 23 missing joins, re-read UTF-8 without truncating infraspecific epithets into species. Preserve exact aliases, exclusivity, P4527 reservation mask, table requirements and identity limits. Does this unlock a new family roster? Post hoc source repair, new ledger only. No claim of taxonomic adjudication.',
 rules='Scientific name index only when no explicit rank or hybrid appears. Retain f. in common author suffix positions (end, closing parenthesis, or followed by ex or in or uppercase author). A common name on a lower-rank record may veto uniqueness but is never offered as a species alias. Keep exact binomials only. P4535 whole-flower extraction and counts. Records missing from original join and prior identities kept separate.')
def species37(v):
    if re.search(r'\b(?:ssp|var|subsp|forma)\.|\s[×x]\s',v):return ''
    if re.search(r'\bf\.(?!\s*(?:$|\)|(?:ex|in)\b|[A-Z]))',v):return ''
    return inv.mat.binomial(v)
def cat37():
    old=prev27()[0];deny={t['family']for _,t in parse35(N27/'local/cases.csv')if t['family']not in old}
    need(len(deny)==3,'mask')
    canon=inv.mat.canon;catalogue={};names=defaultdict(set);aliases=defaultdict(list)
    for i,r in parse35(inv.mat.USDA):
        raw=r['Scientific Name with Author'];s=species37(raw);alias=r['Common Name'];c=r['Symbol']
        if alias:names[canon(alias)].add(c)
        if not s:continue
        names[canon(s)].add(c)
        if r['Synonym Symbol']:aliases[c].append((s,'syn',str(i)))
        elif r['Family'] and r['Family']not in deny:
            need(c not in catalogue,'identity')
            catalogue[c]=[s,r['Family'],i]
            if alias:aliases[c].append((alias,'common',str(i)))
    return catalogue,names,aliases
def fix37(q,log):
    paths=paths35();catalogue,names,aliases=cat37();canon=inv.mat.canon
    # Same field choices as P4535. Nothing learned from outputs enters the source rules.
    taxa={s:c for c,(s,f,i)in catalogue.items()if names[canon(s)]=={c}}
    other={s for c in taxa.values()for s,k,i in aliases[c]if k=='syn'and names[canon(s)]=={c}}
    known=set(taxa)|other
    records=defaultdict(list);parts=defaultdict(list);stats=Counter()
    def add(s,t,line,col,val,a=0,b=0):
        v=inv.clean(val)
        if not v:return
        records[s].append([t,line,col,v,a,b]);stats[t]+=1
    log('catalogue',1,11)
    for i,r in parse35(inv.p.F):
        s=r['standard_taxon_name_binominal'].strip()
        if s not in known:continue
        for k in ['GBIF','TRY','BIEN','eFloras']:
            col=k+'_FC'+(''if k=='eFloras'else '_frequent')
            if not inv.clean(r[col]):continue
            a,b=(0,0)if k=='eFloras'else (int(r[col+'_n']),int(r[k+'_FC_all_n']))
            need(0<a<=b or (a==b==0 and k=='eFloras'),'rates')
            add(s,'KO',i,k,r[col],a,b)
    log('KO',2,11)
    for i,r in parse35(inv.nh.F):
        s=r['taxon'].strip()
        if s not in known:continue
        add(s,'NHM',i,'flower',r['flower colour'])
        for k in ['petal','corolla']:
            v=inv.clean(r[k+' colour'])
            if v:parts[s].append([i,k,v])
    log('NHM',3,11)
    for path in inv.nc.FILES:
        with zipfile.ZipFile(path)as z:
            for record in z.namelist():
                v=json.loads(z.read(record));s=v['taxon'];m=v.get('gbif_match')or {}
                c=taxa.get(s);key=path.parent.name+'/'+record
                for u in v.get('aliases',[]):names[canon(u)].add(c or ('?'+s))
                if s not in known or v['state']!='accepted' or m.get('matchType')!='EXACT' or m.get('status')!='ACCEPTED' or m.get('canonicalName')!=s:continue
                for x in v['fields'].get('Flower Color',[]):add(s,'NCSU',key,x,inv.nc.M.get(x,'unsupported'))
                if c:
                    for u in v.get('aliases',[]):
                        if any(t.get('name') and canon(t['name'])==canon(u) and t.get('source') for t in v.get('english',[])):
                            aliases[c].append((u,'vern',key))
    log('NCSU',4,11)
    for j,path in enumerate(roster16mod.extra):
        for i,r in parse35(path):
            t=field25(r,path.parent.name)
            if not t:continue
            s,k,raw,val,ref,skip=t
            if k=='flower' and s in known and not skip:add(s,path.parent.name,i,'flower',val)
        log(path.parent.name,5+j,11)
    for i,r in parse35(inv.mat.SOURCE/'plants.csv'):
        s=inv.mat.binomial(r['scientific_name']);code=taxa.get(s)
        if code and code==r['symbol'] and r['rank']=='Species' and r['family']==catalogue[code][1]:
            add(s,'USDA',i,'flower',r['Flower Color'])
    records0={v['code']:v for v in readcsv16(U35)}
    old={v['code']:v for v in readcsv16(M31)}
    rows=[];cases=[];stat=Counter()
    for s,c in sorted(taxa.items()):
        ev=records[s]
        if not ev:continue
        opts=[(v,k,i)for v,k,i in aliases[c]if names[canon(v)]=={c} and canon(v)!=canon(s)]
        syn={v:records[v]for v,k,i in opts if k=='syn'and records[v]}
        code,fa,line=catalogue[c]
        was=records0.get(c)
        if was:
            need(was['taxon']==s and json.loads(was['evidence'])==ev,'prior cells')
        row=dict(code=c,taxon=s,genus=s.split()[0],family=fa,line=line,added=not was,old=c in old,
           allowed=allowed36(dict(taxon=s,family=fa)),aliases=pack37(opts),evidence=pack37(ev),components=pack37(parts[s]),synonyms=pack37(syn))
        by=defaultdict(int);unknown=ambig=False;maj=True
        for tab,line0,key,val,a,b in ev:
            by[tab]|=parse37(val);unknown|=not parse37(val)
            ambig|=tab=='NCSU'and '/'in key
            maj&=bool(not b or 2*a>b)
        group=set(by.values())
        explicit=next(iter(group))if len(group)==1 and not(unknown or ambig)and maj and by.get('KO',0).bit_count()<=1 else 0
        if explicit.bit_count()>2:explicit=0
        veto=any(not parse37(v)or parse37(v)&~explicit for _,_,v in parts[s])
        veto|=any(not parse37(v)or parse37(v)&~explicit or b and 2*a<=b for ve in syn.values()for _,_,_,v,a,b in ve)
        two=explicit if len(by)>=2 and not veto else 0
        row.update(explicit=explicit,two=two)
        for key in ['added','allowed','explicit','two','old']:
            if row[key]:stat['new'if not was else 'legacy',key]+=1
        cases.append(row)
    lost=set(records0)-{v['code']for v in cases}
    new={v['code']for v in cases if v['added']}
    remarks=[v['code']for v in readcsv16(I37)if v['code']not in new]
    log('resolve',11,11)
    return dict(rule=FIX37,raw=paths,total=len(cases),added=len(new),lost=sorted(lost),unresolved=remarks,
        warning='Same raw tables and U.S. taxonomy. A changed register is a sensitivity check. Author parsing is conservative and may be imperfect.'),cases,[dict(register=k[0],metric=k[1],n=stat[k])for k in sorted(stat)]
if __name__=='__main__':stage37(U37,fix37,FIX37,[A37,L37,I37],['p4537_identity.py','p4537_labels.py','p4535_sources.py','p4471_panel.py','plant_organ_color.py'])
