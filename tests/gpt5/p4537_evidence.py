"""Rejoin all explicit whole-flower records. Keep qualifiers and lineage separate from color values."""
import p4524_base
from p4537_base import *
from collections import Counter
import re,zipfile
def evid37(q,log):
    ids=paths35();source=readcsv16(U35)
    raw={};sections=defaultdict(Counter);forms=defaultdict(set)
    for r in source:
        for table,line,key,value,hits,total in json.loads(r['evidence']):
            forms[table].add(line);sections[table][value]+=1
    for j,path in enumerate(roster16mod.extra):
        tab=path.parent.name
        for line,v in parse35(path):
            if line not in forms[tab]:continue
            t=field25(v,tab)
            need(t and t[1]=='flower'and not t[-1],'field')
            raw[tab,line]=dict(taxon=t[0],origin=t[4],region=v.get('taxon_distribution',''),comment=v.get('Notes')or v.get('notes')or '',value=inv.clean(t[3]))
        log('region',j+1,6)
    for path in inv.nc.FILES:
        with zipfile.ZipFile(path)as z:
            for rec in z.namelist():
                line=path.parent.name+'/'+rec
                if line not in forms['NCSU']:continue
                v=json.loads(z.read(rec));fields=v['fields']
                raw['NCSU',line]=dict(taxon=v['taxon'],origin='NCSU',region=fields.get('Region of Origin',''),
                    comment=fields.get('Flower Description',''),bloom=fields.get('Flower Bloom Time',''),values=fields['Flower Color'],available=sorted(fields))
    for line,v in parse35(inv.mat.SOURCE/'plants.csv'):
        if line in forms['USDA']:
            raw['USDA',line]=dict(taxon=inv.mat.binomial(v['scientific_name']),origin='USDA',region='',
                bloom=v.get('Bloom Period',''),comment='',value=inv.clean(v['Flower Color']))
    for tab,path,field in [('NHM',inv.nh.F,'taxon'),('KO',inv.p.F,'standard_taxon_name_binominal')]:
        for line,v in parse35(path):
            if line not in forms[tab]:continue
            if tab=='NHM':raw[tab,line]=dict(taxon=v[field].strip(),origin=tab,region='',comment='',value=inv.clean(v['flower colour']))
            else:
                for k in ['GBIF','TRY','BIEN','eFloras']:
                    z=k+'_FC'+(''if k=='eFloras'else '_frequent')
                    if not inv.clean(v[z]):continue
                    raw[tab,line,k]=dict(taxon=v[field].strip(),origin=k,region='',comment='',value=inv.clean(v[z]),
                        hits=int(v[z+'_n'])if k!='eFloras'else 0,total=int(v[k+'_FC_all_n'])if k!='eFloras'else 0)
        log(tab,1,1)
    rows=[];cases=[];fields=Counter()
    for r in source:
        for tab,line,key,val,hits,n in json.loads(r['evidence']):
            z=raw[tab,line,key]if tab=='KO'else raw[tab,line]
            need(r['taxon']==z['taxon'],'literal')
            if tab=='NCSU':need(key in z['values']and inv.nc.M.get(key,'unsupported')==val,'coded')
            else:need(z['value']==val and z.get('total',0)==n and z.get('hits',0)==hits,'value')
            cases.append(dict(code=r['code'],source=tab,line=line,field=key,color=val,hits=hits,total=n,tail=n-hits,
                region=bool(z['region']),comment=bool(z['comment']),bloom=bool(z.get('bloom')),
                origin=digest(str(z['origin']))if z['origin']else '',flags='|'.join(sorted(set(re.findall(
                'matur|young|early|aged|cultivar|variet|season|change|bract|sepal|petal|corolla|stamen',str(z['comment']).lower()))))))
            if tab=='NCSU':fields.update(z['available'])
    for tab,values in sorted(sections.items()):
        for val,size in values.most_common():rows.append(dict(table=tab,literal=val,count=size,basic=val in inv.HUES))
    log('cells',len(cases),len(cases))
    return dict(sources=ids,total=len(cases),species=len(source),counts={k:sum(v.values())for k,v in sections.items()},
        ncsuFields=dict(fields),limit='Literal nonempty fields with P4535 exact identity. Origin references are not necessarily unique. Region and flowering period metadata cannot bind a specific hue to that time. No direct image observation.'),cases,rows
if __name__=='__main__':stage37(A37,evid37,SPEC37['reference'],[],['p4535_sources.py','p4471_panel.py','plant_organ_color.py'])
