"""Read a second collector's stock archive, keeping the condition and colour of the actual item."""
from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree as ET
from urllib.error import HTTPError
from html import unescape
import hashlib
import json
import re
import time
from club_shirt_specimens import SEASONS,aliases
from club_shirt_material import OUT,load_url,get_rows,read,save

DOMAIN='https://thesoccerarchive.com'
def collect():
    assert (OUT/'registration.json').exists()
    catalog=OUT/'collection-index.json'
    if not catalog.exists():
        maps=[e.text for e in ET.fromstring(load_url(DOMAIN+'/sitemap.xml')).findall('./{*}sitemap/{*}loc') if 'sitemap_products_' in e.text]
        assert maps
        base={r['case_id']:aliases(r) for r in get_rows('questions.jsonl')}
        index={k:{s:[] for s in SEASONS} for k in base};sources=[]
        for url in maps:
            data=load_url(url);sources.append(dict(url=url,sha256=hashlib.sha256(data).hexdigest()))
            for loc in ET.fromstring(data).findall('./{*}url/{*}loc'):
                url=loc.text;slug=url.rsplit('/',1)[-1].lower()
                if not ('-home-' in slug and 'shirt' in slug) or re.search('women|anniversary|keeper|mashup|reissue|training|pre-match|retro|football-aid|charity',slug):continue
                for s in SEASONS:
                    if s not in slug:continue
                    for k,names in base.items():
                        if any(slug.startswith(name+'-'+s+'-') for name in names):
                            index[k][s].append(url)
        save(catalog,dict(sources=sources,clubs=index))
    index=read(catalog)['clubs']
    dst=OUT/'collection-specimens.json';records=read(dst) if dst.exists() else {}
    addresses=sorted({min(v,key=lambda u:(len(u),u)) for a in index.values() for v in a.values() if v},key=lambda url:('2018-19' not in url,url))
    start=time.monotonic()
    for i,url in enumerate(addresses,1):
        if url in records:continue
        try:
            raw=load_url(url+'.json');r=json.loads(raw)['product']
            body=unescape(re.sub('<[^>]*>',' ',r['body_html']));body=re.sub(r'\s+',' ',body)
            colors={v.get('option'+str(opt['position'])) for opt in r['options'] if opt['name'].lower() in ('color','colour') for v in r['variants']}
            records[url]=dict(url=url,title=r['title'],colours=sorted(c for c in colors if c),graded=bool(re.search(r'\d\s*/\s*10|condition.{0,15}(excellent|good|great|very good|pristine)|condition\s*(?:grade|rating)?\s*[:\-]?\s*\d',r['title']+' '+body,re.I)),
                sku=[v['sku'] for v in r['variants'] if v.get('sku')],sha256=hashlib.sha256(raw).hexdigest())
        except HTTPError as e:
            records[url]=dict(url=url,error=str(e),retry_after=e.headers.get('Retry-After'))
            if e.code in (403,429):save(dst,records);break
        except Exception as e:records[url]=dict(url=url,error=str(e))
        save(dst,records)
        if i==1 or i%15==0 or i==len(addresses):print(i,'/',len(addresses),'elapsed',round(time.monotonic()-start),'eta',round((time.monotonic()-start)*(len(addresses)-i)/i),flush=True)
        time.sleep(1)
    if not dst.exists():save(dst,records)
if __name__=='__main__':collect()
