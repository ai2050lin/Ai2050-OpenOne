"""Join the finite accession lists by code and identity, keeping shades and missing aliases separate."""
from collections import defaultdict,Counter
from urllib.parse import urljoin
import re,unicodedata,sys,time
from apple_flesh_pages import members
from apple_flesh_fetch import D,TMP,UK,US,fetch,read,save
from apple_flesh_tables import page,clean

HUES={'1':'white','3':'green','4':'yellow','5':'orange','6':'pink','7':'red'}
def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKD',s).casefold() if c.isascii() and c.isalnum())
def us_records():
    us={};table={};codes=read(D/'us-codebook.json')
    for n,hue in HUES.items():
        p=page('us-code-'+n)
        rs=p.xpath("//table[@id='searchtable']//tr[td/a[contains(@href,'accessiondetail')]]")
        block=set();dom=set();rc=0
        for tr in rs:
            a=[clean(c) for c in tr.xpath('td')];assert len(a)==9 and a[7]==n+'+'+n
            i=a[1];u=us.setdefault(i,dict(id=i,accession=a[2],name=a[3],taxon=a[4],url=urljoin(US,tr.xpath('td/a[contains(@href,"accessiondetail")]/@href')[0]),observations=[]))
            assert (u['accession'],u['name'],u['taxon'])==(a[2],a[3],a[4])
            u['observations'].append(dict(hue=hue,inventory=a[8],country=a[5],reported_status=a[6]));block.add(i)
            if u['taxon'].startswith('Malus domestica'):dom.add(i);rc+=1
        table[hue]=dict(reported=codes[n+'+'+n]['count'],rows=len(rs),accessions=len(block),domestic_accessions=len(dom),domestic_rows=rc)
        assert len(block)==codes[n+'+'+n]['count'],table[hue]
    for u in us.values():
        u['domestic']=u['taxon'].startswith('Malus domestica')
        u['hues']=sorted({v['hue'] for v in u['observations']})
    return us,table
def cross():
    us,counts=us_records()
    uk=read(D/'uk-list.json');coverage=read(D/'uk-list-coverage.json')
    assert len(coverage)==5 and all(v['complete'] for v in coverage.values()),coverage
    byuk={};names=defaultdict(set)
    for tag,rs in uk.items():
        for r in rs:
            k=r['acc'];assert k
            u=byuk.setdefault(k,dict(**r,classes=[]))
            assert u['name']==r['name'] and u['variety']==r['variety']
            u['classes'].append(tag);names[norm(r['name'])].add(k)
    links=[]
    for u in us.values():
        if not u['domestic']:continue
        for k in sorted(names.get(norm(u['name']),())):
            b=byuk[k];links.append(dict(us=u['id'],uk=k,us_name=u['name'],uk_name=b['name'],us_hues=u['hues'],uk_labels=b['classes'],kind='normalized primary display name only',eligible=False))
    save(D/'us-accessions.json',us);save(D/'uk-accessions.json',byuk);save(D/'exact-name-links.json',links)
    save(D/'coverage.json',dict(us=counts,uk=coverage,us_unique=len(us),us_domestic=sum(u['domestic'] for u in us.values()),uk_unique=len(byuk),linked=len(links),linked_us=len({l['us'] for l in links}),linked_uk=len({l['uk'] for l in links})))
    print('US codes',counts,'UK',coverage,'exact edges',len(links))
    byh=Counter((tuple(v['us_hues']),tuple(v['uk_labels'])) for v in links)
    print('named intersections',byh,flush=True)
    return us,byuk,links
def select():
    us,uk,edges=cross(); cards={}
    def add(k,reason):
        if k in uk:cards.setdefault(k,[]).append(reason)
    for k,b in uk.items():
        if 'Pinkish' in b['classes']:add(k,'all six pinkish entries')
    for e in edges:
        if any(h in ('orange','red','pink') for h in e['us_hues']):add(e['uk'],'rare U.S. basic hue with exact primary-name match')
    for h,tag in [('yellow','Yellowish'),('green','Greenish'),('white','White')]:
        eligible=sorted([e for e in edges if e['us_hues']==[h] and e['uk_labels']==[tag]],key=lambda x:(norm(x['us_name']),x['us'],x['uk']))
        for e in eligible[:4]:add(e['uk'],'first four same/related shade primary-name pairs for '+h)
    for name in ('Linda','Collins'):
        for k,b in uk.items():
            if b['name']==name:add(k,'previously exposed control')
    save(D/'card-selection.json',dict(uk=cards,scope='All UK pinkish, exact-name US orange/red/pink, first four alphabetic candidates each for US green/yellow/white in corresponding UK filter. Exposed controls separately. Not an unbiased sample of the whole collection.'))
    for k,why in cards.items():
        fetch('uk-card-'+k,uk[k]['url']);time.sleep(.35)
    return cards
if __name__=='__main__':
    (select if len(sys.argv)>1 and sys.argv[1]=='select' else cross)()
