"""Audit categorical colour and trailing period separately on the archived discovery answers."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import urlencode
from urllib.request import Request

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').exists())
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan

BASE=ROOT/'tests/gpt5/result/object_color_source_transfer_v1'
SRC=BASE.parent/'routine-work/run-yl4049xw'
ENTRY=Path(__file__).resolve()
METHOD='object-color-source-final-period-audit.v1'
RULE='Post hoc descriptive audit after observed Green. and Gray. Exact one English word plus one ASCII terminal period and EOS, ignoring surrounding whitespace/case; score gray/grey as synonyms, silver stays distinct. Reproduce original exact gate. On a conflicting card compare both answers for the same noun, frame and card position. Report repeated renderings and distinct nouns separately. No reopening the photo holdout, editing the model or upgrading evidence.'

def read(p):return json.loads(p.read_bytes())
def run(token):
    c=Client(token_file=token);parent=read(BASE/'closeout.json');source=parent['run_id']
    out=checked_dir(BASE/'period-audit',24*2**20,operation='对发现题原始句末标点单独复核')
    lookup=c.request('/runs?'+urlencode(dict(method=METHOD,limit=50)));save(out/'method-query.json',lookup)
    old=read(SRC/'protocol.json')
    p=old|dict(title='同一实物与档案赋色：将生成色词和句号分开复核',objective='原始严格门失败有多少由额外句号解释；遇到档案与常识冲突时模型选哪个？',
        principle=RULE,criteria=RULE,hypothesis='多数已结束答复的参考色正确，同时带多余句号。',alternatives='给出错误的参照色或额外内容。',
        analysis=dict(method_version=METHOD,selection=dict(rule=RULE,exposure='The original format failure and marginal word frequencies were already seen.'),code_sha256=file_sha(ENTRY),scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results']),
        entrypoint_sha256=file_sha(ENTRY),execution_args=['analyze'])
    validate_plan(p);rid='object-source-period-'+digest(p)[:20];save(out/'protocol.json',p)
    if lookup['total']:raise ValueError('Existing method: consult receipt before recomputing')
    receipt=c.request('/runs/'+source+'/receipt?verify=true')
    assert receipt['readback_verified'] and receipt['receipt_sha256']==parent['receipt']
    pf=c.preflight(p);save(out/'preflight.json',pf)
    assert any(r['run_id']==source and r['suggestion']=='reuse_acquisition' for r in pf['matches'])
    reason='逐题复用已自然结束的自由回答，首次把末尾句号与色词错误分开，在冲突卡上检验同一物体换来源后的两种回答。原严格门和未开封样本不变。'
    save(out/'registration.json',c.start(pf,rid,'analysis_only',reason,source))
    def fetch(proof,name):
        a=next(v for v in proof['artifacts'] if v['name']==name)
        with c.http.open(Request(c.base+'/api/test-archive/objects/'+a['sha256'],headers=c.auth),timeout=90) as f:v=f.read(a['size']+1)
        assert len(v)==a['size'] and hashlib.sha256(v).hexdigest()==a['sha256']
        return v
    shutil.copyfile(ENTRY,out/'test.py');save(out/'reproducibility.json',dict(source=source,parent_receipt=parent['receipt'],no_new_forward=True))
    report=dict(run_id=rid,source=source,state='failed',rule=RULE);result=[]
    try:
        qb=fetch(receipt,'questions.jsonl');(out/'questions.jsonl').write_bytes(qb);qs={q['case_id']:q for q in map(json.loads,qb.splitlines())}
        original=list(map(json.loads,fetch(receipt,'case_results.jsonl').splitlines()));counts=defaultdict(Counter);pairs=defaultdict(dict)
        examples=Counter();words=Counter()
        for r in original:
            q=qs[r['case_id']]
            if r.get('missing'):
                assert r['cohort']=='held' and 'generated_ids' not in r
                continue
            txt=r['output'].strip().casefold();match=re.fullmatch('[a-z]+[.]',txt);word=txt[:-1] if match else None
            word='gray' if word=='grey' else word
            assert r['correct']==(r['eos'] and ('gray' if txt=='grey' else txt)==q['expected'])
            scored=bool(match and r['eos']);hit=scored and word==q['expected']
            row={k:r[k] for k in ('case_id','family_id','noun','expected','color','frame','position','source','card','input','output','generated_ids','eos','correct')}
            row.update(run_id=rid,source_run=source,word=word,paint=q['paint'],reference_hit_with_period=hit)
            result.append(row);words[r['output']]+=1
            for key in ['all',r['source']+'/'+r['card'],r['color']+'/'+r['source']+'/'+r['card']]:
                d=counts[key];d['n']+=1;d['single_word_period_eos']+=int(scored);d['strict']+=int(r['correct']);d['word_hit']+=int(hit)
            if r['card']=='opposite':
                pk=(r['noun'],r['frame'],r['position']);pairs[pk][r['source']]=row
            if not hit:examples[(r['noun'],word)]+=1
        joint=Counter();noun=defaultdict(Counter)
        for (n,frame,pos),peers in pairs.items():
            assert set(peers)=={'card','usual'}
            ok=all(v['reference_hit_with_period'] for v in peers.values());joint['n']+=1;joint['both']+=int(ok)
            noun[n]['both']+=int(ok);noun[n]['n']+=1
        report.update(state='completed',counts=counts,pairs=joint,by_noun=noun,words=words,distinct_nouns=len(noun),
            all_pairs_correct_nouns=sum(v['both']==v['n'] for v in noun.values()),absent=len(qs)-len(result),
            mismatches=[dict(noun=k[0],word=k[1],prompts=n) for k,n in examples.items()])
    except Exception as e:report['error']=repr(e)
    (out/'case_results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result),encoding='utf-8')
    save(out/'conclusion.json',report);(out/'output.log').write_text(report.get('error') or 'Scored only original ended discovery answers. Original strict labels verified.',encoding='utf-8')
    if report['state']=='completed':
        def line(k):
            v=counts[k];return f"{v['word_hit']}/{v['n']}"
        brief=['# 常识色、档案色与回答格式','',
            f"原试验的 {len(result)} 份回答均自然结束，严格命中 {counts['all']['strict']}。按本次另外登记的事后口径，{counts['all']['single_word_period_eos']} 份是单个英文词加一个句号，其中 {counts['all']['word_hit']} 份的词义符合指定来源。",'',
            f"空卡问实物 {line('usual/empty')}；同色卡问实物 {line('usual/same')}、问复制品 {line('card/same')}；异色卡问实物 {line('usual/opposite')}、问复制品 {line('card/opposite')}。",'',
            f"同一张冲突卡换问法，实物和复制品两题同时命中 {joint['both']}/{joint['n']} 个配对；共有 {len(noun)} 个物体，{report['all_pairs_correct_nouns']} 个在两种问法和两个位置的四个配对均命中。",'',
            '严格门未通过，400 道留出保持封存；本次分析复用了原题，未新增任何独立物体或模型干预。物类典型色、照片实例色、人工赋色、自由色名及标点分别保留。',
            '', '不同于参照的物体和实际回答词（同物体的多次测量合计）','']
        brief.extend(f"- {e['noun']} → {e['word']}，{e['prompts']} 次。" for e in report['mismatches'])
        (out/'source-diagnostic.md').write_text('\n'.join(brief)+'\n',encoding='utf-8')
    names={'test.py':'script','protocol.json':'protocol','reproducibility.json':'reproducibility','output.log':'log','questions.jsonl':'questions',
           'case_results.jsonl':'case_results','conclusion.json':'results','source-diagnostic.md':'derived','method-query.json':'evidence'}
    save(out/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in names.items() if (out/n).exists()]))
    ack=c.submit(rid,out/'archive-files.json',report['state'],json.dumps(report,ensure_ascii=False))
    assert ack['readback_verified'] and fetch(ack,'conclusion.json')==(out/'conclusion.json').read_bytes() and fetch(ack,'case_results.jsonl')==(out/'case_results.jsonl').read_bytes()
    save(out/'closeout.json',dict(run=rid,receipt=ack['receipt_sha256'],parent=source,evidence=ack['evidence_status'],artifacts=len(ack['artifacts'])))
    if report['state']!='completed':raise RuntimeError(report['error'])
    print(rid,report['counts']['all'],joint,report['all_pairs_correct_nouns'],flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
