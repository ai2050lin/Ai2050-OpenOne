from contextlib import redirect_stdout
from io import StringIO
import json
import sys

from close_sibling_capacity import common_roles, publish, finish, PAGE, ROOT
from unaided_consistency_norms import OUT, WHY, read, file_sha, lines
from build_object_colour_index import lookup

LABEL = '无档案跨实例人类评分与模型复答'


if sys.argv[1]=='archive':
    v=read(OUT/'browser.json')
    assert v['normChecks']==8 and v['cases']==32 and v['empty'] and not v['errors']
    roles=common_roles()
    roles.update(dict.fromkeys(['human-aggregate.json','author-source.json','object-results.json','material-pairs.json',
        'sealed-predictions.json','seal.json','kiwi-part-material.json'],'evidence'))
    roles['view-labels.json']='derived'
    publish(OUT,WHY,roles,['unaided_consistency_norms.py','unaided_consistency_review.py','unaided_consistency_sources.py',
        'unaided_bilingual_score.py','unaided_bilingual_view.html','test_unaided_request_pilot.cjs','build_object_colour_index.py'],sys.argv[2])
elif sys.argv[1]=='memo':
    ids=read(OUT/'lookup.json')
    for name in {i['name'] for i in ids}:
        stream=StringIO()
        with redirect_stdout(stream):
            lookup(name)
        hits=[json.loads(l) for l in stream.getvalue().splitlines() if LABEL in l]
        assert {r['case'] for r in hits}=={i['id'] for i in ids if i['name']==name}
    assert file_sha(OUT/'browser.json')==read(OUT/'readback.json')['browser.json']
    finish(OUT,OUT,3205,'通用物名的实例同色判断与模型复答：猕猴桃和硬币的参照分歧',PAGE)
    print('Verified the GPT5 research memo, 8 noun lookups and 32 case links.')
