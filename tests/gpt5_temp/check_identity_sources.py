"""Post-exposure source addendum for exact hyphen spelling and USDA accession."""
import hashlib
import io
from pathlib import Path
import re
import sys
import requests
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests/gpt5'))
from unaided_crop_identity import OUT,read,save
try:
    import pypdf
except ModuleNotFoundError:
    sys.path.append(str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/Lib/site-packages'))
    import pypdf

w=Path(read(OUT/'work.json')['work'])
pdf='https://peaches.ces.ncsu.edu/wp-content/uploads/2020/04/peachvariety062.pdf?fwd=no'
accession='https://npgsweb.ars-grin.gov/gringlobal/accessiondetail?id=1461584'
ref=dict(url=pdf,title='Potential Peach Varieties for North Carolina, Parker, Galloway & Johnson, January 2006',pages=[],sha256=None,
         finding='University table in the searchable primary document: O-Henry, Y flesh class, 800 chilling hours.',retrieval=[])
second='https://gardening.ces.ncsu.edu/wp-content/uploads/2014/01/peachvariety01-06.pdf?fwd=no'
for url in (pdf,second,pdf.split('?')[0],second.split('?')[0]):
    try:
        res=requests.get(url,timeout=12)
        ref['retrieval'].append([res.url,res.status_code])
        if res.ok and res.content.startswith(b'%PDF'):
            pages=pypdf.PdfReader(io.BytesIO(res.content)).pages
            matches=[i for i,p in enumerate(pages,1) if re.search(r'O-Henry\s*\*?\s+Y\s+800',' '.join(p.extract_text().split()))]
            if matches:
                ref.update(url=res.url,pages=matches,sha256=hashlib.sha256(res.content).hexdigest(),bytes=len(res.content));break
    except requests.RequestException as e:ref['retrieval'].append([url,type(e).__name__])
grin=dict(url=accession,sha256=None,finding='USDA accession PI 566613 is Beauregard sweetpotato. It lists L82-508 as another identifier. This accession cannot establish a separate cassava cultivar.')
try:
    web=requests.get(accession,timeout=15);grin['http']=web.status_code
    if web.ok and all(x.casefold() in web.text.casefold() for x in ('PI 566613','Ipomoea batatas','BEAUREGARD','L82-508')):
        grin['sha256']=hashlib.sha256(web.content).hexdigest()
except requests.RequestException as e:grin['retrieval']=type(e).__name__
save(w/'post-source.json',dict(timing='Independent source check after seeing the alternate-spelling response. No frozen label, threshold or score changed.',
    hyphen=ref,beauregard=grin))
print('Source text checked. Raw hashes present:',bool(ref['sha256']),bool(grin['sha256']),flush=True)
