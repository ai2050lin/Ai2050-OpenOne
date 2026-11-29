"""Archive natural-colon outcome and raw fields, verify name lookup, append one memo entry."""
from contextlib import redirect_stdout
from datetime import datetime,timezone
from io import StringIO
import json
from pathlib import Path
import shutil,sys
from urllib.parse import urlencode
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from neutral_colon_second import D,CACHE,TITLE,WHY,read,save,file_sha,Client
from b29_cache_review import PAGE
from close_sibling_capacity import common_roles,publish,finish
from build_object_colour_index import lookup

def search(token):
    client=Client(token_file=token);out=[]
    for field,term in [('method','unaided-natural-colon-noun-reread.v1')]+[('q',s) for s in ('冒号位置','冒号回读','第二词选源','物名回读','自然冒号')]:
        r=client.request('/runs?'+urlencode({field:term,'limit':100}))
        out.append(dict(field=field,term=term,total=r['total'],items=[(x['id'],x['plan']['title']) for x in r['items']]))
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),metadata_only=True,queries=out))
    print([(v['term'],v['total']) for v in out],flush=True)
def archive(token):
    cap=read(D/'capture.json');view=read(D/'browser.json');assert view['cases']==288 and not view['errors'] and view['empty']
    assert len(view['checked'])>=len(read(D/'view-check.json')['examples'])
    roles=common_roles()|{n:'evidence' for n in ('frame.json','forecast-seal.json','capture.json','blind-forecasts.jsonl','next-history.json')}
    roles['wordnet-license.txt']='reproducibility'
    for n in cap['files']:roles[n]='native_field'
    roles['reference-runtime.zip']='reproducibility';roles['close_neutral_colon.py']='reproducibility'
    ref=CACHE/'reference-runtime.zip';assert file_sha(ref)==read(D/'history.json')['parents']['cache']['files'][ref.name]
    shutil.copyfile(ref,D/ref.name);shutil.copyfile(Path(__file__),D/'close_neutral_colon.py')
    names='neutral_colon_history.py neutral_colon_second.py neutral_colon_run.py neutral_colon_score.py neutral_colon_forecast.py neutral_colon_review.py neutral_colon_view.html test_neutral_colon.cjs b29_cache_native.py b29_cache_review.py b29_cache_metrics.py b29_within_layout.py b29_colour_cache.py b39_colour_continuation.py within_class_colour.py build_object_colour_index.py'.split()
    publish(D,WHY,roles,names,token)
def finalize():
    for noun in ('miniskirt','tiara','bird','hanger'):
        with redirect_stdout(StringIO()) as buf:lookup(noun)
        found=[json.loads(x) for x in buf.getvalue().splitlines() if TITLE in x]
        assert any(Path(x['replay'].split('#')[0]).is_file() and x['model_measured']==(noun!='hanger') for x in found)
    finish(D,D,3251,TITLE,PAGE)
    for n in ('tmp/inductor','tmp/triton','tmp','browser-tmp'):
        p=D/n
        if p.is_dir() and not p.is_symlink() and p.resolve().is_relative_to(D.resolve()) and not any(p.iterdir()):p.rmdir()
    print('Four name lookups and unique memo checked.')
if __name__=='__main__':
    if sys.argv[1]=='next':search(sys.argv[2])
    elif sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':finalize()
