"""Verify pre-response macro vs reflected, polished and transmitted descriptions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen
from pypdf import PdfReader
import csv,hashlib,io,json,re,sys
root=Path(__file__).resolve().parents[2]/'tests/gpt5/result'
new=root/'mineral_full_answer_v1'
reg={q['Mineral Name'].lower():q['Chemistry Elements'].split() for q in csv.DictReader((root/'real_object_color_shared_units_v1/minerals/rruff-2019.csv').open(encoding='utf8'))}
src=json.loads((new/'references.json').read_bytes())['items']
def inspect(r):
    try:
        with urlopen(Request(r['source'],headers={'User-Agent':'AI2050 scientific colour reference'}),timeout=15) as f:b=f.read()
        assert hashlib.sha256(b).hexdigest()==r['sha256']
        text=' '.join(PdfReader(io.BytesIO(b)).pages[0].extract_text().split())
        m=re.search(r'\bColou?r\s*:\s*(.*?)\s*(?:Streak|Luster|Lustre|Optical Class|Anisotropism|Reflectance|R:\s*\()',text,re.I)
        if m and re.search(r'\b'+re.escape(r['name'])+r'\b',text[:140],re.I):
            return f"{r['name']} | {r['group']} | {m[1][:210]}"
    except Exception:return None
with ThreadPoolExecutor(max_workers=4) as ex:
    items=[r for r in src if r.get('sha256') and (r.get('hues',[''])[0] in ('gray','green') or 'O' not in reg[r['name']])]
    extra='oxygen-gray' in sys.argv
    if extra:items=[r for r in src if r.get('sha256') and r not in items]
    for line in ex.map(inspect,items):
        if line and (not extra or re.search('gr[ae]y',line.split('|')[-1].split(';')[0].lower())):print(line,flush=True)
