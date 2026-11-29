from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from fruit_competition_material import OUT
from fruit_history_sources import read
from readback_produce_state import verify
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha

def main(w,token):
    client=Client(token_file=token);rid=read(w/'conclusion.json')['run'];ack=client.request('/runs/'+rid+'/receipt?verify=true')
    assert ack['readback_verified'] and not ack['missing_core_roles']
    spec=read(w/'archive-files.json')
    own=[('component-validation.json','reproducibility'),('browser-check.json','reproducibility'),('query-components.sqlite3','derived'),('query-components-3d.html','derived'),('research-report.md','derived')]
    for n in ['fruit_competition_review.py','fruit_query_replay.html','test_fruit_query_replay.cjs','build_object_colour_index.py']:
        shutil.copyfile(ROOT/'tests/gpt5'/n,w/n);own.append((n,'reproducibility'))
    spec['files'] += [dict(path=n,role=r,retention='important') for n,r in own]
    save(w/'verified-manifest.json',spec);expected={a['path']:file_sha(w/a['path']) for a in spec['files'] if a['retention']!='scratch'}
    current={a['name']:a['sha256'] for a in ack['artifacts']}
    if expected!=current:
        assert all(expected[n]==h for n,h in current.items())
        ack=client.submit(rid,w/'verified-manifest.json','completed','追加物品档案同题来源分解、独立比对、3D 与检索；包含行为失败和实际剂量失配。',ack['manifest_sha256'])
    assert expected=={a['name']:a['sha256'] for a in ack['artifacts']} and not ack['missing_core_roles']
    done=read(OUT/'readback.json') if (OUT/'readback.json').exists() else {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(verify,client,w,a):a for a in ack['artifacts'] if done.get(a['name'])!=a['sha256']}
        for future in as_completed(jobs):
            a=jobs[future];done[a['name']]=future.result();save(OUT/'readback.json',done);print(len(done),'/',len(expected),a['name'],flush=True)
    assert done==expected
    save(OUT/'closeout.json',dict(run=rid,items=len(expected),bytes=sum(a['size'] for a in ack['artifacts']),receipt=ack['receipt_sha256'],evidence=ack['evidence_status'],missing=ack['missing_core_roles'],work=w.name))

if __name__=='__main__':main(Path(sys.argv[1]).resolve(strict=True),sys.argv[2])
