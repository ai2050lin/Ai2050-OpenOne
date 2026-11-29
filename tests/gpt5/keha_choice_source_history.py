"""Check central history and record the Keha et al. source before outcome extraction."""
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import ZipFile
import csv
import io
import re
import sys
import xml.etree.ElementTree as ET

from german_english_colour_reference import D as PAIR, REF, PERRY, Client, checked_dir, file_sha, read, save

D = PAIR.parent/'choice_palette_triangulation_v1'
METHOD = 'human-colour-reference-choice-palette-triangulation.v1'
PAPER = 'https://link.springer.com/article/10.3758/s13428-026-03084-z'
REPO = 'https://osf.io/twqys/?view_only=5a1b08637fd743838dfa5ce8070f0e29'
SOURCES = {
    'dataexp1.csv':'2buc3',
    'Exp1-association-strength.xlsx':'4kas9',
    'Full_Item-Level_Data.xlsx':'9z8nk',
}
SOURCE_QUERY = REPO.split('?',1)[1]

def prepare(token):
    checked_dir(D,2**30,operation='英语十一项色词选择的来源与旧档核对')
    client = Client(token_file=token)
    hits=[]
    for field,term in [('method',METHOD),('q','10.3758/s13428-026-03084-z'),('q','Keha Kalanthroff'),
                      ('q','英语十一色'),('q','德国 颜色参照')]:
        result=client.request('/runs?'+urlencode({field:term,'limit':100}))
        hits.append(dict(field=field,term=term,total=result['total'],ids=[r['id'] for r in result['items']]))
    assert hits[0]['total']==0
    parents={}
    for folder, names in [(PAIR,['identity-seal.json','case_results.jsonl','conclusion.json','next-reference.json']),
                          (REF,['materials.jsonl','questions.jsonl']), (PERRY,['questions.jsonl','case_results.jsonl'])]:
        c=read(folder/'closeout.json')
        r=client.request('/runs/'+c['run']+'/receipt?verify=true')
        assert r['readback_verified'] and not r['missing_core_roles'] and c['receipt']==r['receipt_sha256']
        manifest={a['name']:a['sha256'] for a in r['artifacts']}
        assert all(file_sha(folder/n)==manifest[n] for n in names)
        parents[folder.name]=dict(run=c['run'],receipt=c['receipt'],files={n:manifest[n] for n in names})

    def inventory(path):
        if path.suffix=='.csv':
            with path.open('r',encoding='utf-8-sig',newline='') as f:
                return dict(header=next(csv.reader(f)))
        ns='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
        details={}
        with ZipFile(path) as z:
            idx=ET.fromstring(z.read('xl/workbook.xml')).findall('.//'+ns+'sheet')
            if 'xl/sharedStrings.xml' in z.namelist():
                s=ET.fromstring(z.read('xl/sharedStrings.xml'))
                terms=[''.join(t.text or '' for t in n.iter(ns+'t')) for n in s]
            else:
                terms=[]
            for i, sheet in enumerate(idx,1):
                root=ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
                size=root.find(ns+'dimension')
                first=root.find('.//'+ns+'row')
                header={}
                for cell in ([] if first is None else list(first)):
                    val=cell.findtext(ns+'v')
                    if cell.get('t')=='s' and val is not None: val=terms[int(val)]
                    if cell.get('t')=='inlineStr': val=cell.findtext('.//'+ns+'t')
                    header[re.sub(r'\d','',cell.get('r'))]=val
                details[sheet.get('name')]=dict(extent=size.get('ref') if size is not None else None,header=header)
        return details

    found={}
    for file,target in SOURCES.items():
        url=f'https://osf.io/download/{target}/?{SOURCE_QUERY}'
        path=D/file
        if not path.exists():
            with urlopen(url,timeout=20) as remote:
                data=remote.read(4_000_000)
            assert data and len(data)<4_000_000
            path.write_bytes(data)
        found[file]=dict(url=url,sha256=file_sha(path),bytes=path.stat().st_size,layout=inventory(path))
    save(D/'english-source-preview.json',dict(utc=datetime.now(timezone.utc).isoformat(),method=METHOD,search=hits,
        parents=parents,paper=PAPER,repository=REPO,files=found,
        access='Only checked source file hashes, table dimensions and headers in this setup. No item modes or their cross-source agreement are calculated.'))
    print('Verified three parent receipts and three public English data files.',flush=True)
    for k,v in found.items():
        print(k,v['bytes'],str(v['layout'])[:410],flush=True)


if __name__=='__main__':
    prepare(sys.argv[1])
