"""Verify material and GPU artifacts via the private archive protocol."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import gzip
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from zipfile import ZipFile,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from flower_rectangle_material import MAT,OUT,OLD,REF,USDA,ENTRY,METHOD,GPU_METHOD,read,rows,save,file_sha,digest,Client,COLORS
from readback_produce_state import verify

def verify_material():
    report=read(MAT/'conclusion.json');panel=read(MAT/'panel.json');cells={c['name']:c for r in panel for c in r['cells']}
    used_g=set();used_e=set()
    for r in panel:
        gs={c['genus'] for c in r['cells']};es={c['epithet'] for c in r['cells']}
        assert len(gs)==len(es)==2 and gs.isdisjoint(used_g) and es.isdisjoint(used_e)
        used_g.update(gs);used_e.update(es)
        assert len({q['g_tokens'] for q in r['cells']})==len({q['e_tokens'] for q in r['cells']})==1
    verified=0
    with gzip.open(REF,'rt',encoding='utf8') as f:
        for line in f:
            name,g,_,refs,grade,col=json.loads(line)
            if name in cells:
                q=cells[name];assert (q['genus'],q['refs'],q['grade'],q['color'])==(g,refs,grade,col);verified+=1
    assert len(cells)==verified==4*len(panel) and digest(panel)==report['panel_sha']
    structural=strict=0
    with gzip.open(MAT/'epithet-pairs.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            _,_,gs,num,cs=json.loads(line);assert num==len(gs)*(len(gs)-1)//2
            structural+=num;strict+=sum(cs.values())
    assert (structural,strict)==(report['inventory']['structural'],report['inventory']['strict'])
    save(MAT/'verification.json',dict(identities=verified,unique_genera=len(used_g),unique_epithets=len(used_e),structural=structural,strict=strict))
    shutil.copyfile(ENTRY,MAT/'test.py')
    with ZipFile(MAT/'source-records.zip','w',ZIP_DEFLATED) as z:
        for f in (REF,USDA/'plantlst.txt',USDA/'name-source.json',OLD/'material.json',OLD/'panel.json',OLD/'closeout.json'):
            z.write(f,f.relative_to(OLD.parent).as_posix())
        for n in ('flower_rectangle_material.py','flower_population_panel.py','flower_species_pair.py','flag_corner_material.py','fruit_history_match.py'):
            z.write(ROOT/'tests/gpt5'/n,'tests/gpt5/'+n)
    roles={'test.py':'script','protocol.json':'protocol','questions.jsonl.gz':'questions','case_results.jsonl':'case_results','conclusion.json':'results','output.log':'log','preflight.json':'reproducibility','history.json':'reproducibility','verification.json':'reproducibility','source-records.zip':'reproducibility','source-crosswalk.jsonl.gz':'evidence','epithet-pairs.jsonl.gz':'evidence','panel.json':'evidence'}
    return dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core' if r in ('script','questions','case_results','protocol','results','log') else 'important') for n,r in roles.items()])

def archive(w,level,token):
    c=Client(token_file=token);rid=read(w/'conclusion.json')['run'];ack=None;previous=None
    if level=='material':spec=verify_material()
    else:
        spec=read(w/'archive-files.json');ack=c.request('/runs/'+rid+'/receipt?verify=true')
        if level=='review':
            v=read(w/'validation.json');assert not read(w/'browser-check.json')['errors']
            add={'rectangle-3d.html':'derived','rectangle-lookup.sqlite3':'derived','research-report.md':'derived','quartet-outcomes.json':'derived','validation.json':'reproducibility','browser-check.json':'reproducibility',**{n:'derived' for n in v['parts']}}
            for n in ('flower_rectangle_review.py','flower_rectangle_replay.html','test_flower_rectangle.cjs','build_object_colour_index.py'):
                shutil.copyfile(ROOT/'tests/gpt5'/n,w/n);add[n]='reproducibility'
            spec['files'].extend(dict(path=n,role=role,retention='important') for n,role in add.items());previous=ack['manifest_sha256']
    want={r['path']:file_sha(w/r['path']) for r in spec['files'] if r['retention']!='scratch'}
    if ack is None or {a['name']:a['sha256'] for a in ack['artifacts']}!=want:
        save(w/'checked-files.json',spec);c.submit(rid,w/'checked-files.json','completed','真实学名四格的样本边界、条件对照和反例按实际覆盖登记。',previous)
    ack=c.request('/runs/'+rid+'/receipt?verify=true')
    assert ack['run_id']==rid and not ack['missing_core_roles'] and ack['readback_verified'] and {a['name']:a['sha256'] for a in ack['artifacts']}==want
    name='material' if level=='material' else 'qwen';cp=OUT/(name+'-readback.json');done=read(cp) if cp.exists() else {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks={pool.submit(verify,c,w,a):a for a in ack['artifacts'] if done.get(a['name'])!=a['sha256']}
        for fut in as_completed(tasks):
            a=tasks[fut];done[a['name']]=fut.result();save(cp,done);print(level,len(done),'/',len(want),a['name'],flush=True)
    assert done==want
    method=METHOD if level=='material' else GPU_METHOD
    match=c.request('/runs?'+urlencode(dict(method=method,limit=20)));item=next(i for i in match['items'] if i['id']==rid)
    hit=next(i for i in c.preflight(read(w/'protocol.json'))['matches'] if i['run_id']==rid)
    save(OUT/(level+'-receipt.json'),dict(run=rid,artifacts=len(want),receipt=ack['receipt_sha256'],missing=ack['missing_core_roles'],review=ack['evidence_status'],reason=item.get('reason'),duplicate=hit,work=w.relative_to(ROOT).as_posix()))
if __name__=='__main__':archive(Path(sys.argv[2]).resolve(strict=True),sys.argv[1],sys.argv[3])
