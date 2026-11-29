"""Append reviewed artifacts to the same private run and download every declared object."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5_temp'),str(ROOT/'tests/gpt5'),str(ROOT)]
from fruit_history_sources import OUT,read
from fruit_history_match import DEST
from readback_produce_state import verify
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha

def finish(w,level,token):
    client=Client(token_file=token);rid=read(w/'conclusion.json')['run']
    ack=client.request('/runs/'+rid+'/receipt?verify=true');assert ack['run_id']==rid and ack['readback_verified'] and not ack['missing_core_roles']
    spec=read(w/('manifest.json' if level=='material' else 'archive-files.json'))
    additions={
        'material':[(OUT/'source-verification.json','source-verification.json','reproducibility')],
        'behavior':[(w/'verified-history-3d.html','verified-history-3d.html','derived'),(OUT/'history-lookup.sqlite3','history-lookup.sqlite3','derived'),(OUT/'native-verification.json','native-verification.json','reproducibility'),(OUT/'browser-check.json','browser-check.json','reproducibility'),(ROOT/'tests/gpt5/fruit_history_review.py','review.py','script'),(ROOT/'tests/gpt5/build_object_colour_index.py','build_object_colour_index.py','script')],
        'discovery':[(w/'source-heads-3d.html','source-heads-3d.html','derived'),(w/'head-verification.json','head-verification.json','reproducibility'),(w/'source-browser.json','source-browser.json','reproducibility')],
        'reserve':[(w/'verified-history-3d.html','verified-history-3d.html','derived'),(w/'history-lookup.sqlite3','history-lookup.sqlite3','derived'),(w/'native-verification.json','native-verification.json','reproducibility'),(w/'browser-check.json','browser-check.json','reproducibility'),(w/'path-validation.json','path-validation.json','reproducibility')]
    }[level]
    if level=='reserve':
        additions.append((w/'research-report.md','research-report.md','derived'))
        additions.append((ROOT/'tests/gpt5/fruit_history_held_view.py','fruit_history_held_view.py','reproducibility'))
        if read(w/'path-validation.json')['executed']:
            additions.extend((w/n,n,role) for n,role in [('held-path-3d.html','derived'),('path-browser.json','reproducibility')])
    for orig,name,role in additions:
        if orig.resolve()!=(w/name).resolve():shutil.copyfile(orig,w/name)
        spec['files'].append(dict(path=name,role=role,retention='important'))
    save(w/'verified-manifest.json',spec);expected={v['path']:file_sha(w/v['path']) for v in spec['files'] if v['retention']!='scratch'}
    current={a['name']:a['sha256'] for a in ack['artifacts']}
    if current!=expected:
        assert all(expected[k]==v for k,v in current.items())
        ack=client.submit(rid,w/'verified-manifest.json','completed','追加真实原值与来源复核，保留全部反例及检验边界。',ack['manifest_sha256'])
    assert {a['name']:a['sha256'] for a in ack['artifacts']}==expected and not ack['missing_core_roles']
    progress_path=OUT/('readback-'+level+'.json')
    done=read(progress_path) if progress_path.exists() else {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending={pool.submit(verify,client,w,a):a for a in ack['artifacts'] if done.get(a['name'])!=a['sha256']}
        for task in as_completed(pending):
            a=pending[task];done[a['name']]=task.result();save(progress_path,done);print(level,len(done),'/',len(expected),a['name'],flush=True)
    assert done==expected
    save(OUT/('closeout-'+level+'.json'),dict(run=rid,items=len(done),receipt=ack['receipt_sha256'],missing=ack['missing_core_roles'],review=ack['evidence_status']))

if __name__=='__main__':finish(Path(sys.argv[1]).resolve(strict=True),sys.argv[2],sys.argv[3])
