"""Bounded, credential-free reads of pilot metadata from the publishers."""
import hashlib
import re
import sys
import time
from datetime import datetime, timezone
from html import unescape
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from brick_colour_sources import CASES,D,checked_dir,file_sha,read,save

LD='https://library.ldraw.org/library/official/parts/'
RB='https://rebrickable.com/downloads/'
CDN='https://cdn.rebrickable.com/media/downloads/'

def fetch():
    assert read(D/'registration.json')['state']=='running'
    checked_dir(D,64*2**20,operation='九件目录样件的有限元数据检查')
    src=D/'source-cache'
    src.mkdir(exist_ok=True)
    manifest=D/'source-snapshot.json'
    if manifest.exists():
        entries=read(manifest)
        assert all(file_sha(src/item['file'])==item['sha256'] for item in entries if item.get('file'))
        return
    records=[];start=time.monotonic()
    def get(key,url,limit):
        assert urlsplit(url).hostname in {'rebrickable.com','cdn.rebrickable.com','library.ldraw.org'}
        row=dict(key=key,url=url,utc=datetime.now(timezone.utc).isoformat())
        data=b''
        try:
            with urlopen(Request(url,headers={'User-Agent':'AI2050 catalogue research','Accept-Encoding':'identity'}),timeout=12) as r:
                data=r.read(limit+1)
                row.update(status=r.status,etag=r.headers.get('ETag'),modified=r.headers.get('Last-Modified'),bytes_read=len(data))
                if len(data)>limit:row['error']='Bounded sample exceeds limit';data=b''
                else:
                    path=src/(key+('.gz' if key.startswith('csv-') else '.txt'))
                    path.write_bytes(data);row.update(file=path.name,sha256=hashlib.sha256(data).hexdigest())
        except HTTPError as exc:row.update(status=exc.code,error='publisher endpoint returned HTTP '+str(exc.code))
        except (URLError,TimeoutError,OSError) as exc:row.update(status=None,error=str(exc))
        records.append(row)
        with (D/'output.log').open('a',encoding='utf8') as log:
            print('Source',len(records),key,row.get('status'),row.get('bytes_read'),f'elapsed {time.monotonic()-start:.1f}s',file=log,flush=True)
        print(key,row.get('status'),row.get('bytes_read'),flush=True);return data
    page=get('publisher-download-rights',RB,700_000)
    plain=' '.join(unescape(re.sub('<[^>]*>',' ',page.decode('utf8','replace'))).split()).lower()
    # Do not bulk download if publisher permissions cannot be confirmed from their page.
    authorised='you can use these files for any purpose' in plain
    if authorised:
        for name in ('parts','colors','elements'):
            get('csv-'+name,CDN+name+'.csv.gz',4*2**20)
    for design in CASES:
        get('ld-'+design.replace('/','_'),LD+design+'.dat',350_000)
    get('rb-3001','https://rebrickable.com/parts/3001/brick-2-x-4/',850_000)
    save(manifest,records)
    print('Download permission phrase in official page:',authorised,flush=True)

if __name__=='__main__':fetch()
