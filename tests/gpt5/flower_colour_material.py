"""Obtain only species-level public flower-colour references with data identity and scope."""
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha
OUT=ROOT/'tests/gpt5/result/flower_species_colour_v1'
METHOD='global-species-flower-colour-source-agreement.v1'
URL='https://zenodo.org/api/records/19130722'
PARENT=ROOT/'tests/gpt5/result/routine-work/run-30n_y8il'

def prepare(token):
    checked_dir(OUT,360*2**20,operation='跨库花色物种名录')
    client=Client(token_file=token);matches=[]
    for k,v in [('method',METHOD),('q','19130722'),('q','跨库花色'),('q','同一真实植物')]:
        res=client.request('/runs?'+urlencode({k:v,'limit':25}))
        matches.append(dict(query={k:v},total=res['total'],ids=[r['id'] for r in res['items']]))
    assert matches[0]['total']==0
    parent=json.loads((PARENT/'server-receipt.json').read_bytes())['run_id']
    ack=client.request('/runs/'+parent+'/receipt?verify=true');assert ack['readback_verified']
    for n in ('questions.jsonl','case_results.jsonl','protocol.json'):
        assert next(a['sha256'] for a in ack['artifacts'] if a['name']==n)==file_sha(PARENT/n)
    save(OUT/'history.json',dict(matches=matches,parent=parent,receipt=ack['receipt_sha256']))
    with urlopen(URL,timeout=45) as f:meta=json.load(f)
    source=dict(version=meta['id'],doi=meta['doi'],license=meta['metadata']['license'],authors=[r['name'] for r in meta['metadata']['creators']],files=[])
    for item in meta['files']:
        if not (item['key'].startswith('Species-level_dataset') or item['key']=='README.txt'):continue
        name='species.csv' if item['key'].endswith('.csv') else 'README.txt';p=OUT/name
        if not p.exists():
            with urlopen(item['links']['self'],timeout=100) as src,p.with_suffix('.partial').open('wb') as dst:
                while b:=src.read(1024**2):dst.write(b)
            p.with_suffix('.partial').replace(p)
        with p.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==item['checksum'].split(':')[1] and p.stat().st_size==item['size']
        source['files'].append(dict(local=name,name=item['key'],sha256=file_sha(p),md5=item['checksum'],size=item['size'],url=item['links']['self']))
    assert len(source['files'])==2;save(OUT/'source.json',source)
    print(source['doi'],source['license'],flush=True)

if __name__=='__main__':prepare(sys.argv[1])
