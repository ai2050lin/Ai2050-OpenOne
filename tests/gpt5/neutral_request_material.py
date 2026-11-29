"""Check candidate prompts and exact-prefix reuse on the open discovery objects before registration."""
from datetime import datetime, timezone
from urllib.parse import urlencode
from pathlib import Path
import re
from transformers import AutoTokenizer
from lexicon_specificity_history import D as PREVIOUS, REQUEST, TARGET, ROOT, Client, read, save, file_sha, checked_dir
from unaided_colour_memory import MODEL, CUES, digest, lines, write_lines

D=PREVIOUS.parent/'neutral_word_request_background_v1'
METHOD='neutral-word-request-background.v1'
TITLE='只把请求的 color 换成 word，原来的词汇概率匹配缺口还在吗'
STEM='In a vocabulary exercise, the subject is the everyday object called {noun}. Read the name as referring to an ordinary example of that object. Give one {request} associated with the named object. Answer using a single lowercase English word.'


def prepare(token):
    checked_dir(D,2**30,operation=TITLE)
    client=Client(token_file=token);queries=[]
    for field,word in [('method',METHOD),('q','非指定属性'),('q','词汇背景'),('q','同一物名的请求'),('q','相同物名'),('q','细色词')]:
        v=client.request('/runs?'+urlencode({field:word,'limit':100}))
        queries.append(dict(field=field,term=word,total=v['total'],items=[(r['id'],r['plan']['title']) for r in v['items']]))
    parent_list={}
    for folder,names in [(PREVIOUS,['population.json','lexicons.json','match-audit.json','next-history.json','protocol.json','conclusion.json']),
                         (TARGET,['questions.jsonl','capture.json','protocol.json']),
                         (REQUEST,['questions.jsonl','lexicon.json','protocol.json'])]:
        v=read(folder/'server-receipt.json')
        rr=client.request('/runs/'+v['run_id']+'/receipt?verify=true')
        assert v['receipt_sha256']==rr['receipt_sha256'] and rr['readback_verified'] and not rr['missing_core_roles']
        hs={a['name']:a['sha256'] for a in rr['artifacts']}
        for n in names:assert file_sha(folder/n)==hs[n],(folder,n)
        parent_list[folder.name]=dict(run=rr['run_id'],receipt=rr['receipt_sha256'],files={n:hs[n] for n in names})
    save(D/'history.json',dict(queries=queries,parents=parent_list,utc=datetime.now(timezone.utc).isoformat(),prior=read(PREVIOUS/'next-history.json'),
                               increment='同一物名和格式只变一个请求词，估计任务条件本身怎样移动目标词与对照的概率差。只动用旧开放发现家族。'))
    m=read(PREVIOUS/'population.json')
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    candidates=[(k,t) for k,t in m['table'].items() if t['fit']]
    old={}
    for folder in (TARGET,REQUEST):
        for r in lines(folder/'questions.jsonl'):
            if 'input_ids' in r:old.setdefault(tuple(r['input_ids']),[]).append([folder.name,r['case_id']])
    records=[];token_changes=set();sources=set()
    for k,t in candidates:
        assert not t['held'] and t['family'] not in sources;sources.add(t['family'])
        pair=[]
        for condition in ('word','color'):
            prompt=STEM.format(noun=t['noun'],request=condition)
            assert not set(re.findall('[a-z]+',prompt.lower()))&set(CUES)
            chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            seq=tok.encode(chat,add_special_tokens=False)
            q=dict(case_id='background-'+digest([k,condition])[:20],id=k,family=t['family'],noun=t['noun'],condition=condition,
                   prompt=prompt,actual_input=chat,input_ids=seq,same_in_bound_parents=old.get(tuple(seq),[]))
            pair.append(q)
        left,right=(q['input_ids'] for q in pair)
        assert len(left)==len(right) and left[-1]==right[-1]
        changed=[j for j,(a,b) in enumerate(zip(left,right)) if a!=b]
        assert len(changed)==1 and changed[0]<len(left)-1
        j=changed[0];assert tok.decode([left[j]]).strip()=='word' and tok.decode([right[j]]).strip()=='color'
        token_changes.add((left[j],right[j]))
        for q in pair:q['request_position']=j;q['answer_position']=len(left)-1
        records+=pair
    assert len(token_changes)==1 and len(records)==106
    write_lines(D/'candidate-questions.jsonl',records)
    save(D/'material-preview.json',dict(status='material_only',families=len(candidates),questions=len(records),snapshot=read(TARGET/'protocol.json')['acquisition']['model_snapshot'],
        centres=parent_list,tokenizer_sha=file_sha(MODEL/'tokenizer.json'),questions_sha=file_sha(D/'candidate-questions.jsonl'),
        request_ids=list(next(iter(token_changes))),length_range=[min(len(q['input_ids']) for q in records),max(len(q['input_ids']) for q in records)],
        exact_prompt_hits=sum(bool(q['same_in_bound_parents']) for q in records),scope='Exact keys compared only to the named accessible parent manifests. Check central preflight before any model acquisition. No model forward or score.'))
    print('Paired materials:',len(candidates),'families,',len(records),'questions. Request token IDs',token_changes,flush=True)


if __name__=='__main__':
    import sys
    prepare(sys.argv[1])
