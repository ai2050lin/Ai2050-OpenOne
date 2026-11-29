"""Publish the accession audit, verify retrieval, and append its registered phase once."""
import json
from contextlib import redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
from pathlib import Path
from urllib.parse import urlencode
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tests/gpt5'),str(ROOT)]
from apple_flesh_material import OUT, TITLE, WHY, read, save, Client
from close_sibling_capacity import common_roles, publish, finish
from fresh_identity_view import PAGE
from build_object_colour_index import lookup

DATA = ('frame.json access-policy.json acquisitions.json all-code-coverage.json source-members.json '
        'card-facts.json card-identity-edges.json card-selection.json coverage.json exact-name-links.json '
        'uk-accessions.json uk-list-coverage.json uk-list.json uk-options.json us-accessions.json '
        'us-card-facts.json us-card-selection.json us-codebook.json us-stability.json next-history.json').split()
SCRIPTS = ('apple_flesh_material.py apple_flesh_fetch.py apple_flesh_tables.py apple_flesh_lists.py '
           'apple_flesh_pages.py apple_flesh_join.py apple_flesh_cards.py apple_flesh_consistency.py '
           'apple_flesh_evidence.py apple_flesh_report.py bean_seedcoat_material.py club_shirt_independent.py '
           'club_shirt_material.py club_home_colour_history.py fresh_identity_view.py fresh_identity_view.html '
           'build_object_colour_index.py test_apple_flesh.cjs').split()


def next_history(token):
    client = Client(token_file=token)
    prev = read(OUT/'registration.json')['id']
    assert client.request('/runs/'+prev)['plan']['analysis']['method_version']=='apple-flesh-independent-collection-overlap.v1'
    q = []
    for field,term in [('method','apple-flesh-cut-time-observation-bridge.v1')]+[('q',x) for x in ['苹果果肉','Jonagold','鲜切零时点','鲜切果肉','apple flesh','切面','成熟度']]:
        r=client.request('/runs?'+urlencode({field:term,'limit':100}))
        q.append(dict(field=field,term=term,total=r['total'],items=[(i['id'],i['plan']['title']) for i in r['items']]))
    save(OUT/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=q,
        parent=prev,next_scope='metadata only; 23 named cultivars/8 white and 15 yellow observed at 0 h; separate 14-instrument panel from Bologna. Use original identity, colour and independent specimen criteria. No Qwen evidence.',
        sources=['https://doi.org/10.1111/ijfs.15575','https://doi.org/10.3390/foods10010186']))
    print([(r['term'],r['total']) for r in q],flush=True)


def archive(token):
    b=read(OUT/'browser.json')
    assert b['cases']==2664 and len(b['queries'])==6 and not b['errors']
    assert read(OUT/'validation.json')['source_code_lists']==22
    publish(OUT, WHY, common_roles()|{f:'evidence' for f in DATA}, SCRIPTS, token)


def finalize():
    for term,expected in [('PI 589062','us/1008108'),('1952-125','uk/1952125'),('Sapson','uk/1992133')]:
        buf=StringIO()
        with redirect_stdout(buf):
            lookup(term)
        hits=[json.loads(s) for s in buf.getvalue().splitlines() if TITLE in s]
        assert len(hits)==1 and hits[0]['case']==expected and hits[0]['model_measured'] is False
        assert Path(hits[0]['replay'].split('#')[0]).is_file()
    finish(OUT,OUT,3246,TITLE,PAGE)
    print('Verified name retrieval and the canonical memo.',flush=True)


def cleanup():
    receipt=read(OUT/'closeout.json')
    assert not receipt['missing'] and receipt['artifacts']==len(read(OUT/'readback.json'))
    folder=OUT/'review-temp'
    assert folder.resolve()==OUT.resolve()/'review-temp' and OUT.resolve()==ROOT/'tests/gpt5/result/apple_flesh_overlap_v1'
    if not folder.exists():
        return
    digests={k+'.bin':v['sha'] for k,v in read(OUT/'acquisitions.json').items() if v.get('sha')}
    files=list(folder.iterdir())
    assert all(f.is_file() and not f.is_symlink() and f.name in digests and sha256(f.read_bytes()).hexdigest()==digests[f.name] for f in files)
    nbytes=sum(f.stat().st_size for f in files)
    for f in files:
        f.unlink()
    folder.rmdir()
    save(OUT/'cleanup-record.json',dict(files=len(files),bytes=nbytes,scope='verified temporary HTTP response bodies, after centre per-file readback; normalized observations and source hashes preserved'))
    print('Verified temporary response bodies removed:',len(files),nbytes,'bytes.',flush=True)


if __name__=='__main__':
    action=sys.argv[1]
    if action=='next':
        next_history(sys.argv[2])
    elif action=='archive':
        archive(sys.argv[2])
    elif action=='memo':
        finalize()
    elif action=='cleanup':
        cleanup()
