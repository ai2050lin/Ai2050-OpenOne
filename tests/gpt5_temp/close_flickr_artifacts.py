"""Archive the registered material audit and verify alias navigation after readback."""
from contextlib import redirect_stdout
from io import StringIO
from urllib.parse import urlencode
import json
import sys
from close_sibling_capacity import ROOT, common_roles, publish, finish, PAGE
from flickr_artifact_sources import D,WHY,Client,read,save
from deploy.test_archive_client import runtime_identity

if sys.argv[1]=='prospects':
    client=Client(token_file=sys.argv[2]);queries=[]
    for word in ['Rebrickable','LDraw','积木','商品款号','商品配色']:
        results=client.request('/runs?'+urlencode({'q':word,'limit':12}))
        queries.append(dict(term=word,total=results['total'],items=[r['id'] for r in results['items']]))
    save(D/'source-prospects.json',dict(queries=queries,
        candidate='Official Rebrickable catalog inventory identifies a part and colour; LDraw has authored descriptions, subparts, aliases and printed variants. Documented external IDs may support a join. Actual joint field availability, permission, independent names and family capacity remain to be verified.',
        evidence=['https://rebrickable.com/api/v3/docs/','https://rebrickable.com/api/docs/',
            'https://library.ldraw.org/parts/list?tableSearch=3001.dat'],
        difference='Look for item/variant identity and catalog colour independent of spontaneous mention, and count joint names and reference fields before large collection.'))
    print([(r['term'],r['total']) for r in queries])
elif sys.argv[1]=='archive':
    b=read(D/'browser.json')
    assert b['cases']==106 and b['empty'] and b['missing'] and not b['errors']
    roles=common_roles()|{'pairs.json':'evidence','source.json':'reproducibility','groundings.jsonl':'evidence','source-prospects.json':'derived',
        'reproducibility.json':'reproducibility'}
    save(D/'reproducibility.json',dict(runtime=runtime_identity(),local_source=read(D/'source.json'),
        scope='CPU-only annotation audit; original model activations and colour predictions absent.',
        citation=['B. Plummer et al., Flickr30K Entities, IJCV 2017','P. Young et al., From image descriptions to visual denotations, TACL 2014','Princeton WordNet 3.0']))
    publish(D,WHY,roles,['flickr_artifact_aliases.py','flickr_artifact_review.py','flickr_artifact_sources.py','within_class_colour.py',
        'fresh_identity_view.py','fresh_identity_view.html','test_flickr_artifact_alias.cjs','build_object_colour_index.py'],sys.argv[2])
elif sys.argv[1]=='memo':
    from build_object_colour_index import lookup
    test=read(D/'view-check.json')['conflict']
    for name in ('bike','bicycle',test['id']):
        buf=StringIO()
        with redirect_stdout(buf):lookup(name)
        hits=[json.loads(l) for l in buf.getvalue().splitlines() if '同一照片实物框的双名称与实录色词' in l]
        assert any(h['case']==test['id'] for h in hits)
    finish(D,D,3191,'不同描述者怎样称呼同一件制品及其颜色：单框双名容量',PAGE)
    print('Both alias lookups, exact source ID and the GPT5 research memo verified.')
else:
    raise ValueError('archive or memo')
