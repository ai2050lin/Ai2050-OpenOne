from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
import shutil
import sys

root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root),str(root/'tests/gpt5'),str(root/'tests/gpt5_temp')]
from ordered_object_material import D,ROOT,read,save,file_sha
from deploy.test_archive_client import Client
from readback_produce_state import verify
from close_flower_name_path import memo,archive

def physical():
    client=Client(token_file=sys.argv[2]);r=read(D/'conclusion.json');rid=r['run'];assert not read(D/'browser.json')['errors']
    names={'case_results.jsonl':'case_results','questions.jsonl':'questions','protocol.json':'protocol','registration.json':'reproducibility','preflight.json':'reproducibility','history.json':'reproducibility','validation.json':'evidence','browser.json':'reproducibility','conclusion.json':'results','output.log':'log','真正能比较次序的物品.md':'derived','同色异序配对-3D.html':'derived'}
    for n in ('ordered_object_material.py','ordered_object_review.py','ordered_object_review.html','test_ordered_object_reference.cjs'):
        dest='test.py' if n=='ordered_object_material.py' else n
        shutil.copyfile(ROOT/'tests/gpt5'/n,D/dest);names[dest]='script' if dest=='test.py' else 'reproducibility'
    save(D/'output.log',dict(run=rid,flag_items=r['flags'],bird_classes=r['birds'],matching=r['disjoint'],gpu=False))
    save(D/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in names.items()]))
    previous=client.request('/runs/'+rid+'/receipt?verify=true')['manifest_sha256'] if (D/'closeout.json').exists() else ''
    ack=client.submit(rid,D/'archive-files.json','completed','复用公开文字、原图与原鸟类照片部位标注，保留所有对象的逐对容量及原因。',previous)
    assert ack['readback_verified'] and not ack['missing_core_roles']
    with ThreadPoolExecutor(max_workers=3) as pool:hashes=dict(zip([a['name'] for a in ack['artifacts']],pool.map(lambda a:verify(client,D,a),ack['artifacts'])))
    assert hashes=={n:file_sha(D/n) for n in names};save(D/'readback.json',hashes)
    record=next(x for x in client.request('/runs?'+urlencode(dict(method=read(D/'protocol.json')['analysis']['method_version'])))['items'] if x['id']==rid)
    du=next(x for x in client.preflight(read(D/'protocol.json'))['matches'] if x['run_id']==rid)
    save(D/'closeout.json',dict(run=rid,artifacts=len(hashes),missing=ack['missing_core_roles'],receipt=ack['receipt_sha256'],review=ack['evidence_status'],increment=record['reason'],duplicate=du))

def finish(w,model):
    d=D/'model' if model else D
    assert all(file_sha(w/k)==v for k,v in read(d/'readback.json').items())
    filename='直接给出位置次序时能否答对.md' if model else '真正能比较次序的物品.md'
    page='物品条带-3D.html' if model else '同色异序配对-3D.html'
    body=(w/filename).read_text('utf8').replace(']('+page,'](../../../'+(w/page).relative_to(ROOT).as_posix())
    memo(3166 if model else 3165,'明示真实或错配色序时模型怎样按位置取词' if model else '相同颜色不同次序的真实对照容量及同图羽区迁移审计',body,read(d/'closeout.json'))
    for sub in ['browser-tmp','tmp/torchinductor_Admin','tmp']:
        local=w/sub
        if local.is_dir() and local.resolve().is_relative_to(w.resolve()) and not any(local.iterdir()):local.rmdir()

if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='reference':physical()
    elif cmd=='reference-finish':finish(D,False)
    else:
        w=Path(sys.argv[2]).resolve()
        if cmd=='model':
            assert not read(w/'band-browser.json')['errors']
            archive(w,D/'model',{'物品条带-3D.html':'derived','band-browser.json':'reproducibility','band-validation.json':'reproducibility','band-lookup.json':'derived','直接给出位置次序时能否答对.md':'derived','cue-scores.json':'evidence'},['ordered_object_assessment.py','flag_band_review.py','flag_band_replay.html','test_flag_band.cjs','flag_band_model_audit.py'])
        elif cmd=='model-finish':finish(w,True)
