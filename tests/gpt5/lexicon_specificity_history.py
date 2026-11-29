"""Bind original vocabularies, questions, parent receipts, and prior comparable analyses."""
from datetime import datetime, timezone
from urllib.parse import urlencode
from request_delta_history import D as PREVIOUS, TARGET, REQUEST, ROOT, Client, read, save, checked_dir, file_sha
from fine_spelling_history import D as SPELL
from fine_request_history import FINE

D = PREVIOUS.parent/'request_lexicon_specificity_v1'
METHOD = 'request-lexicon-specificity.v1'
TITLE = '同一物名的请求变化对细色词是否强于匹配的非色词'
WHY = '复用同题整词表，比较细色词与三套词形、词性、义项数和训练背景概率匹配的非色词，在独立物名对中检验问色减问形状的物名配对优势。'


def search(token):
    checked_dir(D, 1024**3, operation=TITLE)
    c = Client(token_file=token)
    hits = []
    for field,term in [('method',METHOD)]+[('q',t) for t in ('非颜色词','非色词','词汇特异','词频匹配','同物名的请求','细色词','颜色词义')]:
        page = c.request('/runs?'+urlencode({field:term,'limit':100}))
        hits.append(dict(field=field,term=term,total=page['total'],items=[(r['id'],r['plan']['title']) for r in page['items']]))
    parents = {}
    for folder,files in [(PREVIOUS,['next-history.json','material.json','protocol.json','case_results.jsonl','conclusion.json']),
                         (TARGET,['questions.jsonl','case_results.jsonl','protocol.json','material.json','capture.json',*read(TARGET/'capture.json')['files']]),
                         (REQUEST,['lexicon.json','matches.json','wordnet-license.txt']), (SPELL,['spelling.json'])]:
        old=read(folder/'closeout.json')
        v=c.request('/runs/'+old['run']+'/receipt?verify=true')
        assert v['readback_verified'] and not v['missing_core_roles'] and v['receipt_sha256']==old['receipt']
        hs={a['name']:a['sha256'] for a in v['artifacts']}
        for n in files:
            assert file_sha(folder/n)==hs[n], (folder,n)
        parents[folder.name]=dict(run=old['run'],receipt=old['receipt'],files={n:hs[n] for n in files})
    save(D/'history.json',dict(queries=hits,parents=parents,increment=WHY,previous=read(PREVIOUS/'next-history.json'),utc=datetime.now(timezone.utc).isoformat()))
    print([(r['term'],r['total']) for r in hits],flush=True)


if __name__=='__main__':
    import sys
    search(sys.argv[1])
