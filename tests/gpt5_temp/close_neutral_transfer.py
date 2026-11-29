"""Close the historical object-pair comparison and retain its retrieval and replication evidence."""
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tests/gpt5'), str(ROOT)]
from b29_cache_review import PAGE
from close_sibling_capacity import common_roles, finish, publish
from neutral_lexicon_transfer_material import D, SOURCE, PREVIOUS, TARGET, TITLE, Client, read, save, file_sha
from neutral_transfer_study import WHY


def next_stage(token):
    client = Client(token_file=token)
    hits = []
    for field, word in [('method', 'object-independent-full-request-shift.v1')] + [
            ('q', w) for w in ('全词表偏移', '统一请求偏移', '关联词请求', '实际首词', '细色词')]:
        record = client.request('/runs?' + urlencode({field:word, 'limit':100}))
        hits.append(dict(term=word,field=field,total=record['total'],
                         items=[(r['id'],r['plan']['title']) for r in record['items']]))
    parents = {}
    for folder in (SOURCE, PREVIOUS, TARGET):
        local = read(folder/'server-receipt.json')
        remote = client.request('/runs/'+local['run_id']+'/receipt?verify=true')
        assert remote['readback_verified'] and not remote['missing_core_roles']
        assert remote['receipt_sha256'] == local['receipt_sha256']
        parents[folder.name] = dict(id=remote['run_id'],receipt=remote['receipt_sha256'])
    plan = ('用原53个开放家族估计问关联词改为问色的全词表平均logit变化。'
            '对历史21对物名的同句式新请求，先只取得关联词一臂并封存每题全词表预测，再打开问色臂。'
            '以不加偏移、训练侧共同色词分布和同类错名加相同偏移为基线，分别检查KL、实际首词与完整回答。'
            '原家族历史暴露继续登记，外部实物24对门另计。')
    save(D/'next-history.json',dict(utc=datetime.now(timezone.utc).isoformat(),parents=parents,queries=hits,
                                     exact=hits[0]['total'],increment=plan))
    print([(h['term'],h['total']) for h in hits],flush=True)


def archive(token):
    v=read(D/'validation.json')
    b=read(D/'browser.json')
    assert v['names']==104 and v['questions']==b['rows']==520 and v['eligible_cases']==126
    assert v['full_vocab_values']==47404032 and v['raw_word_values']==27456 and v['max_error']<1e-9
    assert v['pair_method_form_checks']==168 and v['word_contributions']==3696
    assert b['empty'] and not b['errors'] and len(b['checked'])==6
    roles=common_roles()
    for n in ('material-preview.json','seal.json','lexicons.json','fit.json','pairs.jsonl'):
        roles[n]='evidence'
    roles['word-field.npz']='native_field'
    for n in ('next-history.json','source-verify.json','wordnet-license.txt',Path(__file__).name):
        roles[n]='reproducibility'
    shutil.copyfile(__file__,D/Path(__file__).name)
    scripts=('neutral_transfer_study.py neutral_transfer_score.py neutral_lexicon_transfer_material.py neutral_transfer_review.py '
             'neutral_transfer_view.html test_neutral_transfer.cjs neutral_request_material.py lexicon_specificity_score.py '
             'lexicon_specificity_material.py lexicon_specificity_history.py request_delta_history.py early_fine_history.py '
             'complete_spelling_history.py fine_spelling_history.py fine_request_history.py fine_colour_history.py '
             'two_frame_history.py unaided_colour_memory.py b29_cache_review.py build_object_colour_index.py').split()
    publish(D,WHY,roles,scripts,token)


def memo():
    from build_object_colour_index import lookup
    names=defaultdict(set)
    for r in read(D/'lookup.json'):names[r['name']].add(r['id'])
    for name,ids in names.items():
        with redirect_stdout(StringIO()) as out:lookup(name)
        rows=[json.loads(s) for s in out.getvalue().splitlines() if TITLE in s]
        assert {r['case'] for r in rows if r['model_measured'] and Path(r['replay'].split('#')[0]).is_file()}==ids
    finish(D,D,3267,TITLE,PAGE)
    print('Verified',len(names),'names and',sum(map(len,names.values())),'case links.',flush=True)


if __name__=='__main__':
    if sys.argv[1]=='memo':memo()
    else:{'next':next_stage,'archive':archive}[sys.argv[1]](sys.argv[2])
