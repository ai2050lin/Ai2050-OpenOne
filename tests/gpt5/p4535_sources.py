"""Regenerate candidate labels from pinned public records without response selection."""
import re,zipfile
import p4524_base
from p4535_base import *

def paths35():
    inputs=roster16mod.raws+roster16mod.extra
    expected=read(A16/'offline_plan.json')['spec']['sources']
    need(len(inputs)==10 and all(file_sha(x)==expected[str(x.relative_to(R15.parent))] for x in inputs),'archives')
    need([file_sha(p)for p in roster16mod.raws]==roster16mod.hashes,'core')
    csv0=inv.mat.SOURCE/'plants.csv'
    need(file_sha(csv0)=='aa30143ed0ed5e35f765961ecc84b0a12ecabfa3ebc5e26cd7d89502252eef1a','USDA fields')
    need(file_sha(inv.p.F)=='c160efd080ac560fc933f3b372e90584731be42b3b6d0c975ce9857615f6ebf2','KO')
    inv.nh.check(inv.nh.F.read_bytes())
    return {str(x.relative_to(R15.parent)):file_sha(x)for x in inputs+[csv0,inv.p.F,inv.nh.F]}
def parse35(path,enc='utf-8-sig'):
    with path.open(encoding=enc,newline='',errors='replace' if enc=='cp1252' else 'strict') as f:
        yield from enumerate(csv.DictReader(f),2)
def catalogue35():
    # Read only the family mask of the earlier N27 roster, never select or report reserved identities.
    old=prev27()[0]
    deny={t['family']for _,t in parse35(N27/'local/cases.csv')if t['family']not in old}
    need(len(deny)==3,'family mask')
    codes={};names=defaultdict(set);aliases=defaultdict(list)
    for i,r in parse35(inv.mat.USDA,'cp1252'):
        c=r['Symbol'];raw=r['Scientific Name with Author'];s=inv.mat.binomial(raw);alias=r['Common Name']
        for k in [s,alias]:
            if k:names[inv.mat.canon(k)].add(c)
        if not s or re.search(r'\b(ssp|var|subsp|forma|f)\.|\s[×x]\s',raw):continue
        if r['Synonym Symbol']:aliases[c].append((s,'syn',str(i)))
        elif r['Family'] and r['Family']not in deny:
            need(c not in codes,'catalogue duplicate')
            codes[c]=[s,r['Family'],i]
            if alias:aliases[c].append((alias,'common',str(i)))
    return codes,names,aliases
def source35(q,log):
    paths=paths35();catalogue,names,aliases=catalogue35();canon=inv.mat.canon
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
    rows=[];counts=Counter()
    def fmt(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
    for s,c in sorted(taxa.items()):
        r=records[s]
        if not r:continue
        opts=[(v,k,i)for v,k,i in aliases[c]if names[canon(v)]=={c} and canon(v)!=canon(s)]
        syn={v:records[v]for v,k,i in opts if k=='syn'and records[v]}
        labels={v[3]for v in r};tables={v[0]for v in r}
        y=next(iter(labels)) if len(labels)==1 and labels<=set(inv.HUES)else ''
        counted=[(v[4],v[5])for v in r if v[5]]
        ok=bool(y)and all(2*a>b for a,b in counted)
        altConflict=any(k[3]!=y or k[5] and 2*k[4]<=k[5]for group in syn.values()for k in group)
        partConflict=any(v[2]!=y for v in parts[s])
        fields=len({(v[0],v[2])for v in r})
        dominant=any(b>=10 and 5*a>=4*b for a,b in counted)
        strong=ok and (dominant or fields>=2)
        cross=ok and len(tables)>=2
        conservative=cross and not altConflict and not partConflict
        _,fam,line=catalogue[c]
        row=dict(code=c,taxon=s,genus=s.split()[0],family=fam,line=line,color=y,ok=ok,strong=strong,cross=cross,
            conservative=conservative,dominant=dominant,fields=fields,altConflict=altConflict,partConflict=partConflict,
            tables='|'.join(sorted(tables)),evidence=fmt(r),synonyms=fmt(syn),components=fmt(parts[s]),aliases=fmt(opts))
        rows.append(row)
        for k in ('ok','strong','cross','conservative','altConflict','partConflict','dominant'):
            if row[k]:counts[k]+=1
    log('full join',11,11)
    return dict(source=paths,records=len(rows),limits='No claim of biological independence or natural uniqueness. Multi-valued flower labels are conflicting/unsupported. Petal/corolla and synonym records veto only at conservative grade, never assert a flower color. No life-stage information assumed. Family mask applied.',counts=dict(counts)),rows,[dict(table=k,fields=v) for k,v in sorted(stats.items())]
if __name__=='__main__':
    stage35(U35,source35,SPEC35['eligibility'],[],['p4464_material.py','p4476_inventory.py','plant_organ_color.py','p4516_roster.py','p4527_base.py','p4534_base.py','flower4534_supply.py'])
