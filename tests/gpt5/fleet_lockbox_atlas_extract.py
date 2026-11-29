from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import warnings

from pypdf import PdfReader


ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'tests/gpt5_temp/fleet-lockbox-atlas-v3'
COLOUR=re.compile(r'\b(black|white|gr[ea]y|brown|buff|blue|green|yellow|pink|orange|red|purple|rufous|chestnut|slate|olive)\b',re.I)
PART=re.compile(r'\b(upper\s?parts|upper\s+back|lower\s+back|back|mantle|scapulars?|back\s+feathers|crown|forehead|rump|breast|belly|nape|throat|wing\s+coverts|wing\s+bars?|undertail\s+coverts)\b',re.I)
CONDITION=re.compile(r'\b(breeding|non[- ]breeding|autumn|winter|summer|spring|eclipse|postbreeding|prebreeding|adult|male|female|sexes|adult[- ]like)\b',re.I)
SECTION=re.compile(r'^\s*(IDENTIFICATION|SIMILAR SPECIES|SEXING|AGEING|MOULT|PHENOLOGY)\s*$',re.I|re.M)


def lines(text):
    text=re.sub(r'(?<=[a-z])[-‐]\s*\n\s*(?=[a-z])','',text)
    return re.sub(r'\s+',' ',text).strip()


def extract(meta):
    path=CACHE/meta['file']
    if sha256(path.read_bytes()).hexdigest()!=meta['sha256']:
        raise ValueError('Public atlas source hash changed')
    reader=PdfReader(path)
    result=[]
    for i,page in enumerate(reader.pages[:min(len(reader.pages),4)],1):
        text=page.extract_text() or ''
        united=lines(text)
        windows=[]
        if not united:
            continue
        marks=list(SECTION.finditer(text))
        for index, mark in enumerate(marks):
            end=marks[index+1].start() if index+1<len(marks) else len(text)
            fragment=lines(text[mark.end():end])
            if mark[1].upper() in ('SIMILAR SPECIES','PHENOLOGY'):
                continue
            windows.append({'section':mark[1].upper(),'text':fragment[:3800]})
        result.append({'page':i,'page_sha256':sha256(united.encode()).hexdigest(),'text':united,'sections':windows})
    return meta|{'pages':result}


if __name__=='__main__':
    warnings.simplefilter('ignore')
    seen=set()
    out=CACHE/'atlas-text.jsonl'
    if out.exists():
        for line in out.open(encoding='utf8'):
            row=json.loads(line)
            seen.add(row['file'])
    pending=[meta for line in (CACHE/'downloads.jsonl').read_text(encoding='utf8').splitlines()
             if (meta:=json.loads(line)).get('file') and meta['file'] not in seen]
    with out.open('a',encoding='utf8',buffering=1) as outputs:
        for i,meta in enumerate(pending,1):
            row=extract(meta)
            outputs.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            if i==1 or i%10==0 or i==len(pending):
                print(f'{i}/{len(pending)} + {len(seen)} cached source texts',flush=True)
