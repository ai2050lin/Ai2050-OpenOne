"""Publish first-step control replay and validate protocol, name index and per-token data."""
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from zipfile import ZipFile,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from b39_colour_continuation import D,R,FILES,TITLE,WHY,Client,read,rows,save,file_sha
from b39_continuation_review import PAGE
from close_sibling_capacity import common_roles,publish,finish
from build_object_colour_index import lookup

def search_next(token,method,terms):
    client=Client(token_file=token)
    queries=[]
    for field,term in [('method',method)]+[('q',s) for s in terms]:
        v=client.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,term=term,total=v['total'],items=[(r['id'],r['plan']['title']) for r in v['items']]))
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,metadata_only=True))
    print([(v['term'],v['total']) for v in queries],flush=True)

def archive(token):
    b=read(D/'browser.json');con=read(D/'conclusion.json')
    assert b['cases']==78 and len(b['checked'])==16 and not b['errors'] and con['branches']==len(rows(D/'branches.jsonl'))
    roles=common_roles()
    for f in ('frame.json','capture.json','direct-comparison.json','paired-arms.json','discordances.jsonl','next-history.json','manual-review.json'):
        roles[f]='evidence'
    roles.update({'branches.jsonl':'native_field','first-step.json':'native_field','reference-runtime.zip':'reproducibility','close_b39_continuation.py':'reproducibility'})
    src=R/FILES['native'][0]/'sources.zip'
    assert file_sha(src)==read(D/'history.json')['parents']['native']['files']['sources.zip']
    shutil.copyfile(src,D/'reference-runtime.zip')
    shutil.copyfile(Path(__file__),D/'close_b39_continuation.py')
    names=('b39_colour_continuation.py b39_continuation_frame.py b39_continuation_run.py b39_continuation_arms.py '
           'b39_continuation_score.py b39_continuation_review.py b39_continuation_report.py b39_continuation_view.html '
           'unaided_colour_answer_parser.py test_b39_continuation.cjs build_object_colour_index.py').split()
    publish(D,WHY,roles,names,token)

def finalize():
    for word in ('hill','gravel','cement'):
        target='VG-'+word+'.n.'
        buf=StringIO()
        with redirect_stdout(buf):lookup(word)
        found=[json.loads(s) for s in buf.getvalue().splitlines() if TITLE in s]
        assert len(found)==2 and all(r['model_measured'] is True and r['case'].startswith('VG-') and Path(r['replay'].split('#')[0]).is_file() for r in found)
    finish(D,D,3248,TITLE,PAGE)
    tmp=D/'partial.jsonl'
    if tmp.exists():
        assert D.resolve()==ROOT/'tests/gpt5/result/b39_colour_continuation_v1'
        final={(b['case_id'],b['first']):b for b in rows(D/'branches.jsonl')}
        assert not tmp.is_symlink() and all(b['ids']==final[b['case_id'],b['first']]['ids'][:len(b['ids'])] for b in rows(tmp))
        size=tmp.stat().st_size;tmp.unlink();save(D/'cleanup.json',dict(temporary_checkpoint_bytes=size,all_prefixes_verified_against_final=True))
    for name in ('tmp/inductor','tmp/triton','tmp','browser-tmp'):
        directory=D/name
        if directory.is_dir() and not directory.is_symlink() and directory.resolve().is_relative_to(D.resolve()) and not any(directory.iterdir()):
            directory.rmdir()
    print('Verified three names, canonical memo and removal of redundant checkpoint.',flush=True)

if __name__=='__main__':
    action=sys.argv[1]
    if action=='next':search_next(sys.argv[2],sys.argv[3],sys.argv[4:])
    elif action=='archive':archive(sys.argv[2])
    elif action=='memo':finalize()
