"""Preserve the provenance of two manufacturer colour records for the pilot counterexample."""
import hashlib
import re
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from brick_colour_sources import D,checked_dir,read,save

SHOP='https://www.lego.com/en-us/pick-and-build/pick-a-brick?appearsIn=71840&sort=created_at-desc'
PDF='https://assets.education.lego.com/v3/assets/blt293eea581807678a/blt20437cbdbeb79220/5ebab39d2a79326d92da13ff/element-survey.pdf?locale=en-us'

def collect():
    assert read(D/'registration.json')['state']=='running'
    checked_dir(D,32*2**20,operation='核对制造商公开稀疏字段')
    result=D/'manufacturer.json'
    if result.exists():return
    # Manually transcribed from the official US page (set 71840); only these
    # two selected variants are a witness, never a census of that set or design.
    sample=[dict(design='3001',element='300121',label='BRICK 2X4',colour='Bright Red',quantity=1),
            dict(design='3001',element='300123',label='BRICK 2X4',colour='Bright Blue',quantity=1)]
    audits=[]
    for url,limit in [(SHOP,4*2**20),(PDF,4*2**20)]:
        row=dict(url=url,access_utc=datetime.now(timezone.utc).isoformat())
        try:
            with urlopen(Request(url,headers={'User-Agent':'AI2050 catalogue research'}),timeout=18) as r:
                raw=r.read(limit+1)
                row.update(status=r.status,bytes_read=len(raw))
                if len(raw)<=limit:
                    row.update(sha256=hashlib.sha256(raw).hexdigest(),modified=r.headers.get('Last-Modified'))
                    if url==PDF and raw.startswith(b'%PDF'):
                        from io import BytesIO
                        from pypdf import PdfReader
                        pages=PdfReader(BytesIO(raw)).pages
                        extracted=pages[0].extract_text()
                        row.update(pages=len(pages),element_text_on_first_page='300121' in extracted,
                                   literal_neighborhood=re.findall(r'.{0,25}300121.{0,25}',extracted)[:1])
                else:row['error']='sample download cap reached'
        except (OSError,TimeoutError,ImportError,ValueError,HTTPError,URLError) as exc:
            row.update(error=str(exc),status=getattr(exc,'code',row.get('status')))
        audits.append(row)
    save(result,dict(publisher='The LEGO Group',shop=SHOP,set_id='71840',variants=sample,
        verification='Two product cards transcribed from the US publisher page; match element number, design number, product label, colour and set quantity in the same card. Live pages can change; any direct transport digest is separate from this transcription.',
        education=dict(url=PDF,page=1,element='300121',colour='red',quantity=2,
                        note='Independent publication by the same manufacturer. Same element, no second naming authority. No inference from rendering.'),
        distribution='Factual identifiers and selected attribute observations only. Raw manufacturer images, PDF and page text are not redistributed.',
        retrieval=audits))
    print('Manufacturer references',[(r.get('status'),r.get('bytes_read'),r.get('element_text_on_first_page')) for r in audits],flush=True)

if __name__=='__main__':collect()
