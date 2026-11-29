"""Publish paired request evidence, verify downloads and bind only discovery-selected transfer lists."""
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from b29_cache_review import PAGE
from close_sibling_capacity import common_roles, finish, publish
from neutral_request_material import D, PREVIOUS, TARGET, TITLE, Client, read, save, file_sha, lines
from neutral_request_study import WHY


def next_stage(token):
    c=Client(token_file=token);hits=[]
    for field,term in [('method','neutral-matched-request-lexicon-transfer.v1')]+[('q',w) for w in ('非色词','开放请求','细色词','词汇背景','中性匹配','独立物对')]:
        v=c.request('/runs?'+urlencode({field:term,'limit':100}))
        hits.append(dict(term=term,field=field,total=v['total'],items=[(r['id'],r['plan']['title']) for r in v['items']]))
    parents={}
    for p in (PREVIOUS,TARGET):
        rec=read(p/'server-receipt.json');v=c.request('/runs/'+rec['run_id']+'/receipt?verify=true')
        assert v['readback_verified'] and not v['missing_core_roles'] and v['receipt_sha256']==rec['receipt_sha256']
        parents[p.name]=dict(run=v['run_id'],receipt=v['receipt_sha256'])
    cap=read(D/'capacity.json')['word'];bank=read(D/'word-bank.json');st=read(D/'conclusion.json')
    assert st['technical'] and st['behaviour_gate'] and cap['passed']
    words=cap['support'];ix=[bank['targets'].index(w) for w in words];groups={'fine':words}|{'control'+str(int(b)+1):[group[i] for i in ix] for b,group in cap['groups'].items()}
    assert len(words)==13 and len(set(sum(list(groups.values())[1:],[])))==39
    freeze=dict(source_run=read(D/'registration.json')['id'],capacity=file_sha(D/'capacity.json'),pool=file_sha(D/'word-bank.json'),
        family_pairs_source=file_sha(PREVIOUS/'population.json'),groups=groups,features={w:bank['features'][w] for g in groups.values() for w in g},
        excluded=[w for w in bank['targets'] if w not in words],source_arms=['word'],fit_only=True)
    save(D/'transfer-lexicons.json',freeze)
    save(D/'next-history.json',dict(queries=hits,parents=parents,utc=datetime.now(timezone.utc).isoformat(),transfer=file_sha(D/'transfer-lexicons.json'),
         increment='用已在53个开放家族的关联词请求上冻结的13个细色词和39个非色词，在3265既有21对未参与选词的历史家族上，检验四项既定配对优势门，仅用已存词表。'))
    print([(h['term'],h['total']) for h in hits],len(words),flush=True)


def archive(token):
    b=read(D/'browser.json');v=read(D/'validation.json')
    assert b['rows']==v['cases']==108 and b['empty'] and not b['errors'] and len(b['checked'])>=4
    assert v['checked_family_words']==742 and v['field_coordinates']==4423680 and v['native_logits']==95040 and v['max_error']<1e-9
    assert read(D/'calibration.json')['passed']
    assert all(file_sha(ROOT/k if '/' in k else ROOT/'tests/gpt5'/k)==sha for k,sha in read(D/'protocol.json')['analysis']['selection']['dependencies'].items())
    roles=common_roles()
    for name in ('material-preview.json','seal.json','word-bank.json','native-answers.jsonl','native.json','vocab.json','capacity.json','score-fields.json',
                 'calibration.json','transfer-lexicons.json','candidate-questions.jsonl'):roles[name]='evidence'
    for key in ('native.json','vocab.json'):
        for name in read(D/key)['files']:roles[name]='native_field'
    for name in ('next-history.json','source-receipt.json','wordnet-license.txt'):roles[name]='reproducibility'
    shutil.copyfile(PREVIOUS/'wordnet-license.txt',D/'wordnet-license.txt')
    shutil.copyfile(__file__,D/Path(__file__).name);roles[Path(__file__).name]='reproducibility'
    # Store imports from other script directories under their native basenames for traceable source snapshots.
    for name in ('kv_bf_q14.py','long_color_binding.py','source_binding_resources.py'):
        shutil.copyfile(ROOT/'tests/glm5'/name,D/name);roles[name]='reproducibility'
    scripts=('neutral_request_material.py neutral_request_study.py neutral_request_collect.py neutral_request_bank.py neutral_request_score.py '
             'neutral_request_review.py neutral_request_view.html test_neutral_request.cjs lexicon_specificity_history.py lexicon_specificity_material.py '
             'request_delta_history.py early_fine_history.py complete_spelling_history.py fine_spelling_history.py fine_request_history.py '
             'fine_colour_history.py two_frame_history.py unaided_colour_memory.py unaided_colour_run.py real_object_color_atlas.py within_class_colour.py '
             'build_object_colour_index.py b29_cache_review.py').split()
    publish(D,WHY,roles,scripts,token)


def memo():
    from build_object_colour_index import lookup
    names=defaultdict(set)
    for r in read(D/'lookup.json'):names[r['name']].add(r['id'])
    for name,keys in names.items():
        with redirect_stdout(StringIO()) as out:lookup(name)
        rows=[json.loads(s) for s in out.getvalue().splitlines() if TITLE in s]
        assert {r['case'] for r in rows if r['model_measured'] and Path(r['replay'].split('#')[0]).is_file()}==keys
    finish(D,D,3266,TITLE,PAGE)
    print('Verified',len(names),'names and all case links.',flush=True)


if __name__=='__main__':
    if sys.argv[1]=='memo':memo()
    else:{'next':next_stage,'archive':archive}[sys.argv[1]](sys.argv[2])
