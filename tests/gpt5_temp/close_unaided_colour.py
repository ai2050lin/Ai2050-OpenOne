"""Publish the preregistered no-context run and verify object/coordinate retrieval."""
from contextlib import redirect_stdout
from io import StringIO
import json
import sys
from close_sibling_capacity import common_roles,publish,finish,PAGE
from unaided_colour_history import D,WHY,ROOT,read

def archive(token):
    v=read(D/'browser.json');assert v['prompts']==350 and v['width']==5120 and v['empty'] and not v['errors']
    roles=common_roles()|{'native.json':'reproducibility','excluded.jsonl':'evidence','native-answers.jsonl':'evidence'}
    roles.update({n:'native_field' for n in read(D/'native.json')['files']})
    publish(D,WHY,roles,['unaided_colour_history.py','unaided_colour_memory.py','unaided_colour_run.py','unaided_colour_score.py',
        'unaided_colour_review.py','unaided_colour_replay.html','test_unaided_colour.cjs','within_class_colour.py','build_object_colour_index.py'],token)

def completed():
    from build_object_colour_index import lookup
    for v in read(D/'view-check.json')['checks'].values():
        b=StringIO()
        with redirect_stdout(b):lookup(v['name'])
        hits=[json.loads(x) for x in b.getvalue().splitlines() if '无档案提问前物名末 token 与 B20 原值' in x]
        assert len(hits)==2 and any(h['case']==v['id'] for h in hits)
    title='无档案提问前的物名状态与真实典型色，跨问法和名称家族的原生检验'
    finish(D,D,3193,title,PAGE)
    print('Verified both representative names and the GPT5 research memo.')

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':completed()
