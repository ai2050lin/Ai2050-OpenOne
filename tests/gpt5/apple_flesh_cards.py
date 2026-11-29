"""Separate accession observations from cultivar bibliography and rank relevant U.S. inventories."""
from collections import defaultdict
from urllib.parse import urljoin
from apple_flesh_join import norm,HUES
from apple_flesh_tables import page,clean
from apple_flesh_fetch import TMP,D,read,save,fetch
import re,sys

def card(k,meta):
    p=page('uk-card-'+k)
    foot={}
    for row in p.xpath("//p[strong='References:']/small"):
        foot[clean(row).strip('. ')]=(row.tail or '').strip()
    h=p.xpath("//h2[contains(@class,'fruit')]")[0]
    tax=p.xpath("//h4/i");tax=clean(tax[0]) if tax else None
    result=dict(id=k,url=meta['url'],name=clean(h),species=tax,aliases=[],flesh=[],use=[],picking=[],fingerprint=False,
       other_flesh=[],sources=foot,skin=[],related=[],accessions=[])
    for tag in p.xpath("//h3[small[contains(.,'Accession No')]]"):
        m=re.search(r'(\d{4})\s*-\s*(\d{3,4})',clean(tag))
        if m:result['accessions'].append(''.join(m.groups()))
        if m and ''.join(m.groups())==k:
            result['fingerprint']=bool(tag.xpath(".//*[@title='Genetic Fingerprint']"))
    for para in p.xpath('//p[strong]'):
        label=clean(para.xpath('strong')[0]);ref=para.xpath('sup/text()')
        value=' '.join(' '.join(para.xpath('./text()|./br/following-sibling::text()')).split())
        before=para.xpath('preceding::h3[small[contains(.,"Accession No")]][1]')
        labelacc=re.search(r'(\d{4})\s*-\s*(\d{3,4})',clean(before[0])) if before else None
        acc=''.join(labelacc.groups()) if labelacc else None
        if label=='Synonyms:':result['aliases']=[s.strip() for s in value.split(',') if s.strip()]
        if label not in ('Flesh Colour','Type','Picking time','Ground Colour','Over Colour'):continue
        local=any('staff at nfc' in foot.get(v,'').lower() for v in ref)
        m=dict(value=value,footnotes=ref,accession=acc,local=local)
        if label=='Flesh Colour':result['flesh' if acc==k else 'other_flesh'].append(m)
        elif acc==k:result[{'Type':'use','Picking time':'picking','Ground Colour':'skin','Over Colour':'skin'}[label]].append(m|dict(field=label))
    return result

def parse():
    uk=read(D/'uk-accessions.json');us=read(D/'us-accessions.json');cards={};connect=[]
    us_names=defaultdict(list)
    for i,r in us.items():
        if r['domestic'] and r['name']:us_names[norm(r['name'])].append(i)
    for k in read(D/'card-selection.json')['uk']:
        if not (TMP/('uk-card-'+k+'.bin')).exists():continue
        b=card(k,uk[k]);cards[k]=b
        for name in [b['name'],*b['aliases']]:
            for ix in us_names.get(norm(name),[]):
                connect.append(dict(uk=k,us=ix,via=name,kind='name' if name==b['name'] else 'UK documented synonym; identity needs confirmation'))
    save(D/'card-facts.json',cards);save(D/'card-identity-edges.json',connect)
    print([(r['name'],len(r['aliases']),[x['value'] for x in r['flesh']],[(x['value'],x['footnotes']) for x in r['other_flesh']]) for r in cards.values()],flush=True)
    print('connections',[(cards[e['uk']]['name'],e['via'],us[e['us']]['name'],us[e['us']]['hues']) for e in connect],flush=True)
    return us,cards,connect
def us_sample():
    us,uk,edges=parse()
    # Trace actual inventories for the rare-colour disagreements and one representative
    # of each remaining concordant/nearby literal class with a documented alias.
    chosen={}
    def add(i,why):chosen.setdefault(i,[]).append(why)
    for e in edges:
        s=us[e['us']]
        if set(s['hues']) & {'pink','red','orange'}:add(s['id'],'rare endpoint or synonym in the targeted UK cards')
    for hue in ('green','yellow','white'):
        group=[e for e in edges if us[e['us']]['hues']==[hue]]
        group.sort(key=lambda e:(not bool(uk[e['uk']]['aliases']),norm(us[e['us']]['name']),e['us']))
        if group:add(group[0]['us'],'representative '+hue+' to audit observation and status independence')
    for i,s in us.items():
        if s['name']=='Redfield' and s['domestic']:add(i,'direct counterexample: two pure codes on the same accession')
    save(D/'us-card-selection.json',chosen)
    for i in chosen:
        r=fetch('us-acc-'+i,us[i]['url'],limit=5*2**20)
        if r.get('status') in (502,503,504):
            # The publisher's indexed accession pages use this canonical public route.
            fetch('us-canonical-'+i,us[i]['url'].replace('accessiondetail.aspx?', 'accessiondetail?'),limit=5*2**20)
if __name__=='__main__':
    (us_sample if len(sys.argv)>1 else parse)()
