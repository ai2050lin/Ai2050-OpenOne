"""Add the intact original console log on a new private archive revision."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from flag_corner_material import OUT,read,save,file_sha
from deploy.test_archive_client import Client
from readback_produce_state import verify

def run(token):
    d=OUT.parent/'flower_species_colour_v1';w=d/'analysis';r=read(w/'conclusion.json');rid=r['run']
    log=d/'run.log';entries=[json.loads(l) for l in log.read_text(encoding='utf-8-sig').splitlines() if l.startswith('{')]
    assert entries==[{k:v for k,v in r.items() if k!='source_strings'}] and entries[0]['run']==rid
    c=Client(token_file=token);old=read(w/'server-receipt.json');current=c.request('/runs/'+rid+'/receipt?verify=true')
    assert old['readback_verified'] and old['missing_core_roles']==['log']
    spec=read(w/'files.json');want={e['path']:file_sha(w/e['path']) for e in spec['files']}
    assert want=={e['name']:e['sha256'] for e in old['artifacts']}
    shutil.copyfile(log,w/'original-run.log');spec['files'].append(dict(path='original-run.log',role='log',retention='core'))
    save(w/'with-original-log.json',spec)
    if current['receipt_sha256']==old['receipt_sha256']:
        c.submit(rid,w/'with-original-log.json','completed','补回同次运行的原始控制台日志，日志内运行号与全部公开结论字段逐项一致。原始结果与样本不变。',old['manifest_sha256'])
    ack=c.request('/runs/'+rid+'/receipt?verify=true');want['original-run.log']=file_sha(log)
    assert not ack['missing_core_roles'] and ack['readback_verified'] and want=={e['name']:e['sha256'] for e in ack['artifacts']}
    cp=d/'log-amendment-readback.json';done=read(cp) if cp.exists() else {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks={pool.submit(verify,c,w,e):e for e in ack['artifacts'] if done.get(e['name'])!=e['sha256']}
        for f in as_completed(tasks):
            e=tasks[f];done[e['name']]=f.result();save(cp,done);print(len(done),'/',len(want),e['name'],flush=True)
    assert done==want
    save(d/'closeout-log-amendment.json',dict(run=rid,old_receipt=old['receipt_sha256'],receipt=ack['receipt_sha256'],items=len(want),missing=ack['missing_core_roles'],evidence=ack['evidence_status'],log_sha=file_sha(log)))
if __name__=='__main__':run(sys.argv[1])
