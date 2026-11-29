"""Locate earlier colour studies and verify source manifests before the new name-only test."""
from pathlib import Path
from urllib.parse import urlencode
import sys

from within_class_colour import ROOT,SOURCE,Client,checked_dir,file_sha,read,save

D=ROOT/'tests/gpt5/result/unaided_name_colour_memory_v1'
METHOD='qwen14-unprompted-name-before-colour-question.v1'
WHY='无颜色档案、在提问之前的物名处取原态，检验它能否跨物名预报人类典型色并超过词嵌入和简单基线，再分开核对 Qwen 自由答词。'

def history(token):
    checked_dir(D,3*2**30,operation='无资料物名颜色记忆协议查重')
    c=Client(token_file=token)
    queries=[]
    for field,term in [('method',METHOD),('q','提问前'),('q','CoDa'),('q','无资料'),('q','物名'),('q','B39')]:
        res=c.request('/runs?'+urlencode({field:term,'limit':20}))
        queries.append(dict(term=term,total=res['total'],matches=[dict(id=x['id'],title=x['plan']['title']) for x in res['items']]))
    parents={}
    for folder,receiptfile in [(SOURCE,'server-receipt.json'),(D.parent/'sibling_colour_crossframe_margin_v1','server-receipt.json'),
                               (D.parent/'brick_colour_catalogue_pilot_v1','server-receipt.json')]:
        local=read(folder/receiptfile);rid=local['run_id'];receipt=c.request('/runs/'+rid+'/receipt?verify=true')
        assert receipt['readback_verified'] and receipt['receipt_sha256']==local['receipt_sha256']
        hashes={r['name']:r['sha256'] for r in receipt['artifacts']}
        names=['protocol.json','conclusion.json']+(['external-inventory.json'] if folder==SOURCE else [])
        assert all(file_sha(folder/n)==hashes[n] for n in names)
        parents[str(folder.relative_to(ROOT))]=dict(run=rid,receipt=receipt['receipt_sha256'],files={n:hashes[n] for n in names})
    save(D/'history.json',dict(matches=queries,parents=parents,new_validation=WHY))
    assert queries[0]['total']==0
    print([(r['term'],r['total']) for r in queries],flush=True)

if __name__=='__main__':history(sys.argv[1])
