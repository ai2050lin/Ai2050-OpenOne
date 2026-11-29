from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import unquote, urljoin
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'tests/gpt5')]
from deploy.storage_policy import checked_dir

TMP = ROOT/'tests/gpt5_temp/fleet-lockbox-atlas-v3'
BASE = 'https://www.blascozumeta.com/specie_files/'
COLOUR_CUE = re.compile(r'(?:alb|atr|rubr|erythr|leuc|xanth|cyan|chlor|nigr|melan|virid|purpur|flav|fusc|caerul|caelest|aure|lute|cinere|ruf|castan|brunn)')


def index():
    by_genus = {}
    for url in re.findall(r'href="([\w%.-]+_aranzadi\.pdf)"', (TMP/'atlas-index.html').read_text(encoding='utf8')):
        stem = unquote(url).replace(' ','_')
        match = re.fullmatch(r'\d+_ENG_([A-Z][a-z]+)_([a-z]+)_aranzadi\.pdf', stem)
        if not match:
            continue
        g,s=match.groups()
        if COLOUR_CUE.search(s):
            continue
        by_genus.setdefault(g,[]).append((g+' '+s,url))
    # Broad initial inventory and first choice by order in the publisher directory.
    return [p for options in by_genus.values() for p in options[:2]]


def retrieve(args):
    name, rel = args
    url = urljoin(BASE,rel)
    target = TMP/(unquote(rel).replace(' ','_'))
    try:
        if not target.exists():
            request = Request(url, headers={'User-Agent':'AI2050-source-review/1.0'})
            with urlopen(request,timeout=24) as stream:
                payload = stream.read(15*2**20+1)
            if not payload.startswith(b'%PDF') or len(payload)>15*2**20:
                raise ValueError('source exceeds PDF budget or format')
            target.write_bytes(payload)
            time.sleep(.20)
        return {'taxon':name,'source_url':url,'file':target.name,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    except Exception as exc:
        return {'taxon':name,'source_url':url,'failure':type(exc).__name__+': '+str(exc)}


if __name__=='__main__':
    tasks=index()
    checked_dir(TMP,len(tasks)*5*2**20,operation='Aranzadi 公开图鉴原件缓存')
    status = TMP/'downloads.jsonl'
    start = time.monotonic()
    cnt = 0
    print('source inventory',len(tasks),flush=True)
    with status.open('w',encoding='utf8',buffering=1) as out, ThreadPoolExecutor(max_workers=4) as pool:
        for step, item in enumerate(pool.map(retrieve,tasks),1):
            cnt += 'sha256' in item
            out.write(json.dumps(item,ensure_ascii=False,separators=(',',':'))+'\n')
            if step==1 or step%8==0 or step==len(tasks):
                elapsed=time.monotonic()-start
                print(f'{step}/{len(tasks)} verified {cnt} · {elapsed:.0f}s · ETA {elapsed*(len(tasks)-step)/step:.0f}s',flush=True)
