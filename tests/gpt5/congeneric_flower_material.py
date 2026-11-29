"""USDA accepted names and public cross-checked flower references, with archive preflight."""
import json
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha
DATA=ROOT/'tests/gpt5/result/flower_species_colour_v1'
OUT=DATA/'congeneric-alias-card'
METHOD='congeneric-flower-alias-reference-key.v1'
DATASET='https://api.gbif.org/v1/dataset/705922f7-5ba5-49ab-a75d-722e3090e690'

def prepare(token):
    checked_dir(OUT,3*2**30,operation='同属俗名、学名与参考卡查重')
    c=Client(token_file=token);queries=[]
    for k,v in [('method',METHOD),('q','同属不同花色'),('method','global-flower-congeneric-green-white.v1'),('method','plant-alias-organ-identity.v1'),('q','档案赋色'),('q','同属双名')]:
        r=c.request('/runs?'+urlencode({k:v,'limit':30}));queries.append(dict(key=k,term=v,count=r['total'],ids=[a['id'] for a in r['items']]))
    assert queries[0]['count']==0
    parents={}
    for w,names in [(DATA/'analysis',['flower-references.jsonl.gz']),(ROOT/'tests/gpt5/result/routine-work/run-clei57xs',['questions.jsonl','case_results.jsonl']),(ROOT/'tests/gpt5/result/routine-work/run-30n_y8il',['questions.jsonl','case_results.jsonl']),(ROOT/'tests/gpt5/result/routine-work/run-0iu68ny8',['questions.jsonl','case_results.jsonl'])]:
        rid=json.loads((w/'server-receipt.json').read_bytes())['run_id'];ack=c.request('/runs/'+rid+'/receipt?verify=true');assert ack['readback_verified']
        for n in names:assert file_sha(w/n)==next(a['sha256'] for a in ack['artifacts'] if a['name']==n)
        parents[rid]=ack['receipt_sha256']
    save(OUT/'history.json',dict(queries=queries,parents=parents))
    with urlopen(DATASET,timeout=40) as f:meta=json.load(f)
    url='https://plants.sc.egov.usda.gov/DocumentLibrary/Txt/plantlst.txt'
    dest=OUT/'plantlst.txt'
    if not dest.exists():
        with urlopen(url,timeout=75) as src,dest.with_suffix('.partial').open('wb') as f:
            while b:=src.read(1024**2):f.write(b)
        dest.with_suffix('.partial').replace(dest)
    with dest.open('rb') as f:assert b'Scientific Name with Author' in f.readline()
    save(OUT/'name-source.json',dict(title=meta['title'],related_registry_license=meta['license'],related_registry_doi=meta['doi'],url=url,sha256=file_sha(dest),bytes=dest.stat().st_size))
    print([(q['term'],q['count']) for q in queries],flush=True)
if __name__=='__main__':prepare(sys.argv[1])
