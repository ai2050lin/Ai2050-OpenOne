"""Match published used-garment records to the frozen clubs by exact title tokens."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit
from urllib.error import HTTPError
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from xml.etree import ElementTree as ET
from html import unescape
import hashlib
import json
import re
import time
import unicodedata
from club_shirt_material import OUT, get_rows, read, save, load_url

DOMAIN='https://classic11.com'
SEASONS=('2018-19','2017-18','2019-20')
NAMES={'Bor. Mönchengladbach':['borussia monchengladbach'],'1899 Hoffenheim':['hoffenheim'],'Bayern München':['bayern munich'],'Borussia Dortmund':['dortmund'],'1. FC Nürnberg':['nuremberg'],'Inter':['inter milan','internazionale'],'AC Milan':['ac milan'],'AS Roma':['as roma','roma'],'Spal':['spal'],'Lazio Roma':['lazio'],'SSC Napoli':['napoli'],'Genoa CFC':['genoa'],'Torino FC':['torino'],'Paris Saint-Germain':['psg','paris saint germain'],'Olympique Lyonnais':['lyon'],'Olympique Marseille':['marseille'],'FC Schalke 04':['schalke'],'Brighton & Hove Albion':['brighton'],'Wolverhampton Wanderers':['wolves'],'Tottenham Hotspur':['tottenham'],'Atlético Madrid':['atletico madrid'],'Athletic Club':['athletic bilbao'],'Olympique Lyonnais':['lyon']}
def slug(s):
    s=''.join(c for c in unicodedata.normalize('NFKD',s.lower()) if not unicodedata.combining(c))
    return re.sub('[^a-z0-9]+','-',s).strip('-')
def aliases(r):
    keys=set(NAMES.get(r['noun'],[])+[r['noun'],r['alias']])
    if r['noun']=='AC Milan':keys.discard('Milan')
    return {slug(k) for k in keys}
def get_links():
    source=DOMAIN+'/sitemap.xml';root=ET.fromstring(load_url(source));urls=[e.text for e in root.findall('.//{*}loc') if 'sitemap_products_' in e.text]
    assert urls
    links=set();maps=[]
    for url in urls:
        b=load_url(url);maps.append(dict(url=url,sha256=hashlib.sha256(b).hexdigest()))
        for node in ET.fromstring(b).findall('./{*}url/{*}loc'):
            addr=node.text.split('?')[0]
            if '/products/' in addr and any('/'+s+'-' in addr for s in SEASONS) and '-home-' in addr:
                links.add(addr)
    return maps,sorted(links)
def lookup(url):
    root=json.loads(load_url(url+'.json'))['product']
    t=root['title'];raw=root['body_html'];body=unescape(re.sub('<[^>]*>',' ',raw));body=re.sub(r'\s+',' ',body).strip()
    m=re.search(r'\bcolou?r\s*:\s*(.+?)(?=\s+(?:Size|Seasons?|Brand|Product|Manufacturer|Made|Team|Condition|Material|Players|Code|SKU|Sleeve|Dimensions|Please|Official|Pit to|Chest)\b|$)',body,re.I)
    col=m[1].strip(' .') if m else None
    if col and len(col)>100:col=None
    actual=bool(re.search(r'condition of this|condition of the shirt|condition.{0,70}\d{1,2}\s*/\s*10',body,re.I))
    return dict(url=url,title=t,colour=col,individually_graded=actual,sku=[v['sku'] for v in root['variants'] if v.get('sku')],body_sha256=hashlib.sha256(raw.encode()).hexdigest())
def collect():
    assert (OUT/'registration.json').is_file()
    dest=OUT/'specimen-index.json'
    if dest.is_file():inventory=read(dest)
    else:
        maps,links=get_links();inventory={'maps':maps,'clubs':{}}
        for r in get_rows('questions.jsonl'):
            candidates={}
            for season in SEASONS:
                picks=[]
                for u in links:
                    title=urlsplit(u).path.split('/')[-1]
                    if not title.startswith(season+'-'):continue
                    tail=title[len(season)+1:]
                    if not any(tail.startswith(k+'-home-') for k in aliases(r)):continue
                    if re.search('keeper|goalie|training|pre-match|retro|reproduction|football-aid|charity|sponsorless|womens|women-s|anniversary|mashup|limited-edition|home-away|rugby|basketball',tail):continue
                    picks.append(u)
                candidates[season]=sorted(picks,key=lambda u:(len(u),u))
            inventory['clubs'][r['case_id']]=candidates
        save(dest,inventory)
    refs=OUT/'specimens.json';docs=read(refs) if refs.exists() else {}
    targets=sorted({v[0] for seasons in inventory['clubs'].values() for v in seasons.values() if v})
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending={pool.submit(lookup,url):url for url in targets if url not in docs}
        for i,f in enumerate(as_completed(pending),1):
            url=pending[f]
            try:docs[url]=f.result()
            except Exception as e:docs[url]={'url':url,'error':str(e)}
            save(refs,docs)
            if i==1 or i%15==0 or i==len(pending):print('Physical catalogue',i,'/',len(pending),'elapsed',round(time.monotonic()-start,1),'eta',round((time.monotonic()-start)*(len(pending)-i)/i,1),flush=True)
    if not refs.exists():save(refs,docs)

def retry():
    refs=OUT/'specimens.json';docs=read(refs)
    selected=[url for url,row in docs.items() if '429' in row.get('error','')]
    selected.sort(key=lambda url:('2018-19' not in url,url))
    start=time.monotonic()
    for i,url in enumerate(selected,1):
        time.sleep(3)
        try:docs[url]=lookup(url)
        except HTTPError as e:
            if e.code!=429:continue
            delay=e.headers.get('Retry-After','60')
            try:wait=float(delay)
            except ValueError:wait=(parsedate_to_datetime(delay)-datetime.now(timezone.utc)).total_seconds()
            print('Rate limit; retry after',wait,'seconds',flush=True)
            if wait>120:break
            time.sleep(max(1,wait))
            try:docs[url]=lookup(url)
            except HTTPError:break
        save(refs,docs)
        if i==1 or i%8==0 or i==len(selected):print(i,'/',len(selected),'elapsed',round(time.monotonic()-start),'eta',round((time.monotonic()-start)*(len(selected)-i)/i),flush=True)
if __name__=='__main__':
    import sys
    if sys.argv[1:] == ['retry']:retry()
    else:collect()
