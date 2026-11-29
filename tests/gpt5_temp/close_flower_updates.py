"""Submit the paired update analysis, independently download, and confirm original-question lookup."""
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from urllib.parse import urlencode

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from flower_update_factors import OUT,WHY,Client,read,save,file_sha
from flower_update_review import PAGE
from close_dual_name_colour import finish
from readback_produce_state import verify


def archive(token):
    b=read(OUT/'browser.json');assert b['axes']==2 and b['parentLinked'] and not b['errors']
    roles={'test.py':'script','questions.jsonl':'questions','protocol.json':'protocol','case_results.jsonl':'case_results',
        'conclusion.json':'results','output.log':'log','paired-updates.npz':'evidence','strata.jsonl':'evidence','validation.json':'evidence',
        'history.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility','reproducibility.json':'reproducibility',
        PAGE:'derived','研究结果.md':'derived','browser.json':'reproducibility','lookup.json':'derived','view-check.json':'reproducibility'}
    for n in ['flower_update_factors.py','flower_update_review.py','flower_update_view.html','test_flower_update.cjs','build_object_colour_index.py']:
        shutil.copyfile(ROOT/'tests/gpt5'/n,OUT/n);roles[n]='reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in roles.items()]))
    expected={n:file_sha(OUT/n) for n in roles};rid=read(OUT/'conclusion.json')['run'];cl=Client(token_file=token)
    ack=cl.submit(rid,OUT/'archive-files.json','completed',WHY)
    assert ack['readback_verified'] and not ack['missing_core_roles'] and expected=={a['name']:a['sha256'] for a in ack['artifacts']}
    save(OUT/'server-receipt.json',ack)
    cp=OUT/'readback.json';done=read(cp) if cp.is_file() else {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(verify,cl,OUT,a):a for a in ack['artifacts'] if done.get(a['name'])!=a['sha256']}
        for f in as_completed(futures):
            a=futures[f];done[a['name']]=f.result();save(cp,done)
    assert done==expected
    p=read(OUT/'protocol.json');match=next(r for r in cl.preflight(p)['matches'] if r['run_id']==rid)
    assert match['new_validation']==WHY and match['suggestion']=='reuse_results'
    listed=cl.request('/runs?'+urlencode(dict(method=p['analysis']['method_version'],limit=15)))
    assert any(r['id']==rid and r['reason']==WHY for r in listed['items'])
    save(OUT/'closeout.json',dict(run=rid,work=OUT.relative_to(ROOT).as_posix(),receipt=ack['receipt_sha256'],
        artifacts=len(done),missing=ack['missing_core_roles'],review=ack['evidence_status'],duplicate=match))
    print(len(done),'artifacts independently downloaded, duplicate index verified',rid,flush=True)


if sys.argv[1]=='archive':archive(sys.argv[2])
elif sys.argv[1]=='memo':
    from build_object_colour_index import lookup
    target='Leycesteria gracilis';buf=StringIO()
    with redirect_stdout(buf):lookup(target)
    hits=[json.loads(s) for s in buf.getvalue().splitlines() if '同题换属名和换问法的逐层颜色更新' in s]
    assert len(hits)==2 and len({r['case'] for r in hits})==2
    finish(OUT,OUT,3188,'配对实物名字与问法各自如何改变原生白黄分差',PAGE)
    print('Two name-index hits, the GPT5 research memo appended.')
else:raise ValueError('archive or memo')
