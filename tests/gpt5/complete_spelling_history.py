"""Find prior continuation acquisitions and verify the open artifact manifests."""
from datetime import datetime, timezone
from urllib.parse import urlencode
from fine_spelling_history import D as SPELL, FINE, REQUEST, ROOT, Client, read, save, file_sha, checked_dir
from unaided_colour_memory import lines

D = SPELL.parent/'fine_colour_complete_forms_v1'
METHOD = 'fine-colour-complete-spelling-logprob.v1'
TITLE = '完整十四词的物名偏好是否跨大小写延续'
WHY = '在同一批物名和直接颜色及形状请求上，补测五个大写词首分片后的实际续片条件概率，用十四个完整词、首片和错续片比较大小写双向迁移。'

def history(token):
    checked_dir(D, 4*2**30, operation=TITLE)
    c = Client(token_file=token)
    terms = [('method',METHOD)] + [('q',w) for w in ('完整词序列','词形','教师强制','细色词','条件第二词','多词元','Amber')]
    hits = []
    for field,term in terms:
        v=c.request('/runs?'+urlencode({field:term,'limit':100}))
        hits.append(dict(field=field,term=term,total=v['total'],ids=[(t['id'],t['plan']['title']) for t in v['items']]))
    parents={}
    need={SPELL:['case_results.jsonl','spelling.json','protocol.json','history.json','next-history.json'],
          REQUEST:['questions.jsonl','answer-states.npz','material.json','matches.json','history.json','protocol.json','readouts.jsonl'],
          FINE:['capture.json', *read(FINE/'capture.json')['files']]}
    for folder, names in need.items():
        a=read(folder/'closeout.json');reply=c.request('/runs/'+a['run']+'/receipt?verify=true')
        assert reply['readback_verified'] and not reply['missing_core_roles'] and a['receipt']==reply['receipt_sha256']
        hs={v['name']:v['sha256'] for v in reply['artifacts']}
        for name in names: assert file_sha(folder/name)==hs[name]
        parents[folder.name]=dict(run=a['run'],receipt=a['receipt'],open_artifacts=list(hs),files={n:hs[n] for n in names})
    files=read(REQUEST/'history.json')['parents']
    for name in ('unaided_name_colour_memory_v1','unaided_colour_shape_request_v1'):
        p=files[name]; rec=c.request('/runs/'+p['run']+'/receipt?verify=true');assert rec['readback_verified'] and rec['receipt_sha256']==p['receipt']
        parents[name]=dict(run=p['run'],receipt=p['receipt'],open_artifacts=[x['name'] for x in rec['artifacts']])
    rs=[r for r in lines(SPELL/'case_results.jsonl') if r['panel'] in ('request','reference') and r['values']]
    ids={6091,1143,34,44667,54};generated=[r['case_id'] for r in rs if r['first'] in ids]
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=hits,parents=parents,prev=read(SPELL/'next-history.json'),
        rows=len(rs),natural_first_piece_matches=generated,increment=WHY,
        reuse='上述物名原档保存答前状态、自由回答与部分完整首步词表；原生成分片不含强制前缀后的完整词表或逐层 KV。中心检索范围以上述词和开放父档为限。'))
    print([(x['term'],x['total']) for x in hits],len(rs),generated,flush=True)
if __name__=='__main__':
    import sys
    history(sys.argv[1])
