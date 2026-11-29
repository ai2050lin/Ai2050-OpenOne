"""Check whether a complete two-genus by two-epithet design has already been run."""
from pathlib import Path
from urllib.parse import urlencode
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from flower_population_panel import OUT,read,save,checked_dir
from deploy.test_archive_client import Client
def search(token):
    path=checked_dir(OUT.parent/'flower_name_rectangles_v1',4*2**20,operation='复查属名和种加词正交更换的已有花色研究')
    client=Client(token_file=token);parent=read(OUT/'closeout.json');ack=client.request('/runs/'+parent['run']+'/receipt?verify=true')
    assert ack['receipt_sha256']==parent['receipt'] and ack['readback_verified'] and not ack['missing_core_roles']
    queries=[]
    for k,v in [('method','flower-real-binomial-rectangle.v1'),('q','属名'),('q','种加词'),('q','同属'),('q','四个真实学名'),('q','epithet')]:
        hit=client.request('/runs?'+urlencode({k:v,'limit':80}));queries.append(dict(query=[k,v],total=hit['total'],items=[dict(id=r['id'],title=(r.get('plan') or {}).get('title'),state=r['state']) for r in hit['items']]))
    save(path/'history.json',dict(queries=queries,parent=parent['run'],receipt=parent['receipt'],increment='Four naturally occurring binomials form a two by two matrix: changing just the shared genus or just the identical species epithet distinguishes a genus-conditioned output bias from an epithet effect and a common colour prior. Former panels are ordinary sample or same-genus pairs without identical epithets crossed over two genera. Capacity must be frozen and registered before any new analysis.'))
    print([(q['query'],q['total']) for q in queries],flush=True)
if __name__=='__main__':search(sys.argv[1])
