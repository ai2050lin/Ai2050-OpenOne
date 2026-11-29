"""Check the source clauses for the proposed, pre-response hand-specimen labels."""
from concurrent.futures import ThreadPoolExecutor
import hashlib, io, json, re
from pathlib import Path
from urllib.request import Request, urlopen
from pypdf import PdfReader
root=Path(__file__).resolve().parents[2]/'tests/gpt5/result/real_object_color_shared_units_v1/minerals'
rows=json.loads((root/'inventory.json').read_bytes())['rows']
def extract(r):
    with urlopen(Request(r['url'],headers={'User-Agent':'AI2050 scientific colour reference'}),timeout=25) as f:b=f.read()
    assert hashlib.sha256(b).hexdigest()==r['sha256']
    s=' '.join(PdfReader(io.BytesIO(b)).pages[0].extract_text().split())
    phrase=re.search(r'\bColou?r\s*:\s*(.*?)\s*(?:Streak|Luster|Lustre|Optical Class|Reflectance)\s*:',s,re.I)[1]
    return r['name']+' | '+r['hues'][0]+' | '+phrase[:280]
with ThreadPoolExecutor(max_workers=4) as ex:
    for text in ex.map(extract,[r for r in rows if r['status']=='single macro hue' and r['hues'][0] in ('gray','green')]):print(text,flush=True)
