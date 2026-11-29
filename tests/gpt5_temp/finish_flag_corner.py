"""Attach frozen references and verify each declared private archive object."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile
import hashlib
import shutil
import sys
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from flag_corner_material import MAT,OUT,ENTRY,METHOD,GPU_METHOD,read,rows,save,file_sha
from readback_produce_state import verify
from deploy.test_archive_client import Client

def material():
    rec=rows(MAT/'case_results.jsonl');checked=0
    with ZipFile(OUT/'flagpedia-640.zip') as z:
        for r in rec:
            if r['image'] is None:continue
            raw=z.read(r['image']);img=Image.open(BytesIO(raw)).convert('RGBA')
            assert hashlib.sha256(raw).hexdigest()==r['pixel_sha']
            assert all(list(img.getpixel(tuple(pt)))==rgb for pt,rgb in zip(r['coords_xy'],r['rgba'],strict=True))
            assert r['row'][28]==r['history'];checked+=len(r['rgba'])
    panels=rows(MAT/'panel.jsonl')
    assert len({(r['stage'],r['split_group']) for r in panels})==len({r['split_group'] for r in panels})
    save(MAT/'source-verification.json',dict(original_rgba_checked=checked,source_rows=len(rec),matched_panel=len(panels)))
    shutil.copyfile(ENTRY,MAT/'test.py')
    src=read(OUT/'sources.json')
    for n in [*src,'sources.json']:shutil.copyfile(OUT/n,MAT/n)
    files={'test.py':'script','protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','output.log':'log','history.json':'reproducibility','preflight.json':'reproducibility','source-verification.json':'reproducibility','sources.json':'reproducibility','designs.npz':'evidence','panel.jsonl':'evidence','modern-only.json':'results',**{n:'evidence' for n in src}}
    return [dict(path=n,role=v,retention='important') for n,v in files.items()]

def finish(w,level,token):
    client=Client(token_file=token);rid=read(w/'conclusion.json')['run']
    if level=='material':
        entries=material();previous=None
    else:
        ack=client.request('/runs/'+rid+'/receipt?verify=true');previous=ack['manifest_sha256']
        entries=read(w/'archive-files.json')['files']
        for n,role in [('flag-replay.html','derived'),('flags.sqlite3','derived'),('browser-check.json','reproducibility'),('source-native-verification.json','reproducibility'),('research-report.md','derived'),('review.py','reproducibility'),('replay-template.html','reproducibility'),('test-replay.cjs','reproducibility')]:
            entries.append(dict(path=n,role=role,retention='important'))
    save(w/'verified-manifest.json',dict(schema='research_test_files.v1',files=entries))
    ack=client.submit(rid,w/'verified-manifest.json','completed','真实旗面双来源实物参照、设计留出和完整逐题结果按实际测量边界归档。',previous)
    ack=client.request('/runs/'+rid+'/receipt?verify=true')
    want={r['path']:file_sha(w/r['path']) for r in entries if r['retention']!='scratch'}
    assert want=={a['name']:a['sha256'] for a in ack['artifacts']} and not ack['missing_core_roles']
    cp=OUT/(level+'-readback.json');done=read(cp) if cp.exists() else {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks={pool.submit(verify,client,w,a):a for a in ack['artifacts'] if done.get(a['name'])!=a['sha256']}
        for fut in as_completed(tasks):
            a=tasks[fut];done[a['name']]=fut.result();save(cp,done);print(level,len(done),'/',len(want),a['name'],flush=True)
    assert done==want
    method=METHOD if level=='material' else GPU_METHOD
    search=client.request('/runs?'+urlencode(dict(method=method,limit=20)));item=next(r for r in search['items'] if r['id']==rid)
    hit=next(r for r in client.preflight(read(w/'protocol.json'))['matches'] if r['run_id']==rid)
    save(OUT/('closeout-'+level+'.json'),dict(run=rid,work=str(w.relative_to(ROOT)),items=len(want),receipt=ack['receipt_sha256'],missing=ack['missing_core_roles'],evidence=ack['evidence_status'],dedup=hit,reason=item.get('reason')))

if __name__=='__main__':finish(Path(sys.argv[1]).resolve(strict=True),sys.argv[2],sys.argv[3])
