"""Retrieve authoritative pH observations after checking the centre for earlier work."""
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import hashlib
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tests/gpt5'), str(ROOT)]
from dual_name_identity_colour import Client, checked_dir, read, save
from handbook_streak_registry import PdfReader

OUT = ROOT/'tests/gpt5/result/pigment_ph_naming_v1'
METHOD = 'real-extract-numeric-ph-word.v1'
MODEL_METHOD = 'qwen-real-extract-numeric-ph-word.v1'
WHY = '核对独立设定的数值 pH 与实物提取液的实录色名；同一溶液条件换材料、同物名换条件，区分材料与状态的作用。'
URLS = ['https://ijcrt.org/papers/IJCRT1134587.pdf','https://www.ijcrt.org/papers/IJCRT1134587.pdf']

def search(token):
    checked_dir(OUT, 80*2**20, operation='植物提取液条件与实录色名预检')
    client = Client(token_file=token)
    hits = []
    for key, term in [('method',METHOD),('method',MODEL_METHOD),('q','pH'),('q','指示剂'),('q','提取液'),('q','烹调'),('q','同一常见物名')]:
        rsp = client.request('/runs?'+urlencode({key:term,'limit':60}))
        hits.append(dict(term=term,total=rsp['total'],items=[(i['id'],i.get('reason','')[:180]) for i in rsp['items']]))
    parents = {}
    for folder in ('vaw_state_colour_v1','carrot_tissue_colour_v1'):
        prior = read(OUT.parent/folder/'closeout.json')
        ack = client.request('/runs/'+prior['run']+'/receipt?verify=true')
        assert ack['readback_verified'] and ack['receipt_sha256']==prior['receipt']
        parents[prior['run']]=prior['receipt']
    save(OUT/'history.json',dict(hits=hits,parents=parents,new_validation=WHY))
    print([(h['term'],h['total']) for h in hits],flush=True)
    if any(h['total'] for h in hits[:2]):raise RuntimeError('Review same-method result before new execution')

def source():
    assert (OUT/'history.json').is_file()
    failures=[]
    for url in URLS:
        try:
            with urlopen(Request(url,headers={'User-Agent':'AI2050 research'}),timeout=18) as resp:
                data=resp.read(7*2**20)
            assert data.startswith(b'%PDF') and len(data)<7*2**20
            doc=PdfReader(BytesIO(data))
            pages=[p.extract_text(extraction_mode='layout') for p in doc.pages]
            idx=next(i for i,p in enumerate(pages) if 'Prussian' in p and 'Fluorescent' in p)
            # Inspect spatially laid-out factual cells. Only derived factual data are redistributed.
            save(OUT/'source-identity.json',dict(url=url,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),page=idx+1,other_attempts=failures))
            print(pages[idx],flush=True)
            return
        except Exception as exc:failures.append([url,repr(exc)])
    save(OUT/'source-identity.json',dict(url=None,failures=failures))
    print(failures)
if __name__=='__main__':
    if sys.argv[1]=='search':search(sys.argv[2])
    else:source()
