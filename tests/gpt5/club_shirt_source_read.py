"""Bounded retrieval of public source pages; retain factual provenance, keep displays local."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin,urlparse
from urllib.request import Request,urlopen
import hashlib
import json
import re
import sys
import time

from lxml import html
from PIL import Image
OUT=Path(__file__).resolve().parents[2]/'tests/gpt5/result/club_shirt_independent_v1'
CACHE=OUT/'review'
CACHE.mkdir(exist_ok=True)
def save(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=1),'utf8')
def read(p):
    return json.loads(p.read_text('utf8'))
def fetch(url,limit):
    req=Request(url,headers={'User-Agent':'Mozilla/5.0 (compatible; AI2050 historical material research)'})
    with urlopen(req,timeout=18) as f:
        b=f.read(limit+1)
        if len(b)>limit:raise ValueError('exceeds byte ceiling')
        return b,f.geturl()
def sha(b):
    return hashlib.sha256(b).hexdigest()
def page(task):
    k,url=task
    b,origin=fetch(url,9*2**20)
    doc=html.fromstring(b,base_url=origin)
    doc.make_links_absolute(origin)
    images=[]
    for e in doc.xpath('//meta[@property="og:image"]|//img|//source[@srcset]'):
        value=e.get('content') or e.get('data-src') or e.get('src') or e.get('srcset','').split(' ')[0]
        if value and not value.startswith('data:'):
            p=e
            for i in range(3):
                if p.getparent() is None:break
                p=p.getparent()
            ctx=' '.join(p.text_content().split())
            images.append(dict(url=urljoin(origin,value),alt=(e.get('alt') or '')[:200],near=ctx[:420]))
    anchors=[(a.get('href'),(' '.join(a.text_content().split()))[:200]) for a in doc.xpath('//a[@href]')]
    for e in doc.xpath('//script|//style|//header|//nav|//footer|//aside'):e.drop_tree()
    paragraphs=[' '.join(e.text_content().split()) for e in doc.xpath('//p|//h1|//h2|//h3|//figcaption')]
    save(CACHE/(k+'.json'),dict(images=images,links=anchors,paragraphs=[p for p in paragraphs if p]))
    return dict(url=url,origin=origin,sha256=sha(b),bytes=len(b))
def picture(task):
    k,url=task
    b,origin=fetch(url,12*2**20)
    im=Image.open(BytesIO(b)).convert('RGB')
    if min(im.size)<170:raise ValueError('insufficient resolution '+str(im.size))
    size=im.size
    im.thumbnail((1080,1080))
    im.save(CACHE/(k+'.jpg'),quality=90)
    return dict(url=url,origin=origin,sha256=sha(b),size=size)
def run(mode,keys):
    assert (OUT/'registration.json').is_file()
    source=read(OUT/('sources.json' if mode=='pages' else 'image-sources.json'))
    dest=OUT/('source-hashes.json' if mode=='pages' else 'image-hashes.json')
    results=read(dest) if dest.exists() else {}
    now=time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(page if mode=='pages' else picture,(k,url)):(k,url) for k,url in source.items()
                 if (not keys or k in keys) and 'sha256' not in results.get(k,{})}
        for f in as_completed(futures):
            k,url=futures[f]
            try:results[k]=f.result()
            except Exception as e:results[k]=dict(url=url,error=str(e))
            save(dest,results)
            print(len(results),'/',len(source),k,results[k].get('bytes',results[k].get('error','image')),round(time.monotonic()-now,1),'s',flush=True)
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2:])
