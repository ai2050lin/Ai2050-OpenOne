"""Seal the completed 77-item study and verify each object has both replay links."""
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import argparse
import json
import shutil
import sys
from pathlib import Path
from urllib.parse import urlencode
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from two_frame_history import D,TITLE,WHY,Client,read,save,file_sha
from unaided_colour_memory import lines
from b29_cache_review import PAGE
from close_sibling_capacity import publish,finish,common_roles
from build_object_colour_index import lookup

def search(token):
    client=Client(token_file=token)
    checks=[]
    for key,term in [('method','object-fine-colour-within-basic-cross-frame.v1')]+[('q',w) for w in
            ('细分色词','同一典型色','色词粒度','同类错名','实际选词','同名另一问','非基本色')]:
        r=client.request('/runs?'+urlencode({key:term,'limit':100}))
        checks.append(dict(field=key,term=term,total=r['total'],items=[(x['id'],x['plan']['title']) for x in r['items']]))
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),metadata_only=True,queries=checks))
    print([(r['term'],r['total']) for r in checks])

def archive(token):
    validation=read(D/'validation.json');browser=read(D/'browser.json');meta=read(D/'native.json')
    assert browser['empty'] and not browser['errors'] and browser['cases']==validation['questions']
    assert browser['checked']==[s['id'] for s in read(D/'view-check.json')['samples']]
    for n,h in meta['files'].items():assert file_sha(D/n)==h
    roles=common_roles()|{k:'evidence' for k in ('panel.jsonl','items.jsonl','excluded.jsonl','material-seal.json','native-answers.jsonl','pairs.jsonl','calibration.json','next-history.json','native.json')}
    roles['position-fields.npz']='native_field'
    roles.update({n:'native_field' for n in meta['files']})
    frozen=read(D/'protocol.json')['analysis']['selection']['dependencies']
    for n,h in frozen.items():
        stem=(ROOT/n if '/' in n else ROOT/'tests/gpt5'/n)
        assert file_sha(stem)==h
        if '/' in n:
            shutil.copyfile(stem,D/stem.name);roles[stem.name]='reproducibility'
    shutil.copyfile(__file__,D/Path(__file__).name);roles[Path(__file__).name]='reproducibility'
    wordnet_license=ROOT/'tests/gpt5/result/colon_reference_conflict_v1/wordnet-license.txt'
    assert file_sha(wordnet_license)==read(wordnet_license.parent/'readback.json')[wordnet_license.name]
    shutil.copyfile(wordnet_license,D/wordnet_license.name);roles[wordnet_license.name]='reproducibility'
    scripts=sorted(set(n for n in frozen if '/' not in n)|set(('two_frame_typical.py two_frame_review.py two_frame_view.html test_two_frame_typical.cjs '
        'colon_reference_conflict.py neutral_colon_history.py unaided_bilingual_colour.py within_class_colour.py '
        'real_object_color_material.py build_object_colour_index.py').split()))
    publish(D,WHY,roles,scripts,token)

def finalize():
    for m in lines(D/'pairs.jsonl'):
        with redirect_stdout(StringIO()) as stream:lookup(m['noun'])
        hits=[json.loads(l) for l in stream.getvalue().splitlines() if TITLE in l]
        assert {r['case'] for r in hits if r['model_measured'] and Path(r['replay'].split('#')[0]).is_file()}==set(m['answers'])
    finish(D,D,3258,TITLE,PAGE)
    for sub in ('tmp/inductor','tmp/triton','tmp','browser-tmp'):
        p=D/sub
        if p.is_dir() and not p.is_symlink() and p.resolve().is_relative_to(D.resolve()) and not any(p.iterdir()):p.rmdir()
    print('Verified name index and canonical memo.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['next','archive','memo']);p.add_argument('--token-file')
    a=p.parse_args()
    if a.action=='memo':finalize()
    else:{'next':search,'archive':archive}[a.action](a.token_file)
