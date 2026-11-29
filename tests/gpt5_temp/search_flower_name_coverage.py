"""Check prior private runs and data identities before preparing a population-sampled census."""
from pathlib import Path
import sys
from urllib.parse import urlencode
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from flag_corner_material import read,save,checked_dir,file_sha
from deploy.test_archive_client import Client

def check(token):
    result=ROOT/'tests/gpt5/result'
    out=checked_dir(result/'flower_name_coverage_v1',2*2**20,operation='代表性物种覆盖研究的查重和父档案核验')
    base=result/'flower_species_colour_v1';c=Client(token_file=token);queries=[]
    for key,v in [('method','flower-stratified-unaided-coverage.v1'),('q','花色'),('q','物种'),('q','概率抽样'),('q','同属'),('q','属先验')]:
        hit=c.request('/runs?'+urlencode({key:v,'limit':100}))
        queries.append(dict(query=[key,v],total=hit['total'],matches=[dict(id=r['id'],title=(r.get('plan') or {}).get('title') or r.get('title') or '',state=r['state']) for r in hit['items']]))
    parents=[]
    for n in ('closeout-log-amendment.json','green-white-pairs/closeout.json','congeneric-alias-card/verified-receipt.json','congeneric-alias-card/order-audit/closeout.json'):
        x=read(base/n);rid=x.get('run_id') or x['run'];ack=c.request('/runs/'+rid+'/receipt?verify=true')
        print(n,rid,ack['receipt_sha256'],flush=True)
        assert ack['receipt_sha256']==(x.get('receipt_sha256') or x['receipt']) and ack['readback_verified'] and not ack['missing_core_roles']
        parents.append(dict(id=rid,receipt=ack['receipt_sha256'],artifacts=len(ack['artifacts']),review=ack['evidence_status']))
    material=base/'analysis/flower-references.jsonl.gz';a=c.request('/runs/'+parents[0]['id']+'/receipt?verify=true')
    ref=next(v for v in a['artifacts'] if v['name']==material.name)
    assert file_sha(material)==ref['sha256']
    save(out/'history.json',dict(queries=queries,parents=parents,reference=ref,increment='Estimate unaided basic-colour naming for a probability sample from the species reference frame. Prior studies measured external genus prediction, deliberately contrasted green/white congeners, and prompted alias/table identity. Check retrieved titles and selection rules before freezing. Distinguish random representative and contrast-enriched panels with separate denominators; keep unconfirmed names and unexecuted rows. No new scores or model inference in this search.'))
    print([(r['query'],r['total']) for r in queries]);print('verified parents',len(parents),'frozen reference bytes',ref['size'])
if __name__=='__main__':check(sys.argv[1])
