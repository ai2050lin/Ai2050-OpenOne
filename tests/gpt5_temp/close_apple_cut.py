"""Close the registered fresh-cut study and verify its per-cultivar retrieval."""
from contextlib import redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tests/gpt5'), str(ROOT)]
from apple_cut_time import Client, METHOD, OUT, TITLE, WHY, read, save
from build_object_colour_index import lookup
from close_sibling_capacity import common_roles, publish, finish
from fresh_identity_view import PAGE

DATA = ('frame.json acquisitions.json access-policy.json china-observations.json italy-observations.json '
        'italy-supp-check.json spain-study-check.json spain-sheet-check.json spain-observations.json '
        'spain-reference-observations.json spain-Table1.xlsx cross-sources.json cross-check.json '
        'genotype-name-index.json next-history.json').split()
SCRIPTS = ('apple_cut_time.py apple_cut_sources.py apple_cut_extract.py apple_cut_join.py apple_cut_review.py '
           'apple_flesh_material.py apple_flesh_fetch.py bean_seedcoat_material.py club_shirt_catalogue.py '
           'club_shirt_catalogue_access.py club_shirt_independent.py club_shirt_material.py club_home_colour_history.py '
           'fresh_identity_view.py fresh_identity_view.html build_object_colour_index.py test_apple_cut_time.cjs').split()
NEXT = 'unaided-b39-first-step-colour-continuation.v1'


def next_history(token):
    client = Client(token_file=token)
    rid = read(OUT/'registration.json')['id']
    assert client.request('/runs/'+rid)['plan']['analysis']['method_version'] == METHOD
    evidence = read(OUT.parent/'photo_colour_native_coverage_v1'/'conclusion.json')
    parents = [evidence['run'], *evidence['parents'], read(OUT.parent/'photo_colour_random_readout_v1'/'closeout.json')['run']]
    parent_plans = {}
    for parent in parents:
        item = client.request('/runs/'+parent)
        parent_plans[parent] = dict(title=item['plan']['title'], method=item['plan']['analysis']['method_version'])
    queries = []
    for field, term in [('method',NEXT)] + [('q',x) for x in ('绿灰','完整回答','原生恢复','等幅','多步自由生成','首词','标点','冒号','末层选词','首步干预','gravel')]:
        result = client.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,term=term,total=result['total'],items=[(r['id'],r['plan']['title']) for r in result['items']]))
    save(OUT/'next-history.json', dict(utc=datetime.now(timezone.utc).isoformat(), queries=queries, parents=parent_plans,
         scope='Metadata only. Verify exact object-only text, checkpoints, append-only decoding, measured arm/dose and availability of previously generated continuations before further inference. Count first-token changes separately from actual answer-colour changes, equivalent answers with a delayed colour, ambiguities and truncation. Open parent cases cannot support an independent replication claim.'))
    print([(q['term'],q['total']) for q in queries],flush=True)


def archive(token):
    b = read(OUT/'browser.json')
    assert b['cases']==179 and len(b['queries'])==7 and not b['errors']
    assert read(OUT/'validation.json')['workbook_reference_cells']==1986
    assert read(OUT/'cross-check.json')['strict_pairs']==0
    script = Path(__file__)
    shutil.copyfile(script, OUT/script.name)
    roles = common_roles() | {f:'evidence' for f in DATA} | {script.name:'reproducibility'}
    publish(OUT, WHY, roles, SCRIPTS, token)


def finalize():
    for term, expected in [('PI 588941','jonagold'),('Nagafu 12','nagafu12'),('Indo','indo')]:
        buf=StringIO()
        with redirect_stdout(buf):
            lookup(term)
        hits=[json.loads(s) for s in buf.getvalue().splitlines() if TITLE in s]
        assert len(hits)==1 and hits[0]['case']=='freshcut/'+expected and hits[0]['model_measured'] is False
        assert Path(hits[0]['replay'].split('#')[0]).is_file()
    finish(OUT,OUT,3247,TITLE,PAGE)
    print('Verified three name lookups and canonical GPT5 memo.',flush=True)


def cleanup():
    receipt=read(OUT/'closeout.json')
    assert receipt['artifacts']==len(read(OUT/'readback.json')) and not receipt['missing']
    folder=OUT/'review-temp'
    assert OUT.resolve()==ROOT/'tests/gpt5/result/apple_cut_time_v1' and folder.resolve()==OUT.resolve()/'review-temp'
    if not folder.exists():
        return
    expected={k+'.bin':v['sha'] for k,v in read(OUT/'acquisitions.json').items() if v.get('sha')}
    expected['italy-supp-review.pdf']=read(OUT/'italy-supp-check.json')['sha256']
    expected['italy-supp-review.png']='7ca649bf05d2daea347edaaf29c308eadb9c986bd30fe683a13cefe6a9239469'
    files=list(folder.iterdir())
    assert {p.name for p in files}==set(expected)
    assert all(p.is_file() and not p.is_symlink() and sha256(p.read_bytes()).hexdigest()==expected[p.name] for p in files)
    size=sum(p.stat().st_size for p in files)
    for p in files:
        p.unlink()
    folder.rmdir()
    save(OUT/'cleanup-record.json',dict(files=len(files),bytes=size,scope='verified temporary public source payloads and PDF check images after per-file archive readback; original CC-BY workbook retained'))
    print('Cleaned',len(files),'verified temporary files,',size,'bytes.',flush=True)


if __name__=='__main__':
    {'next':next_history,'archive':archive,'memo':finalize,'cleanup':cleanup}[sys.argv[1]](*sys.argv[2:])
