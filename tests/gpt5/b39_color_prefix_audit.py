"""Retrospective read of the six recorded tokens, without continuing the generation."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from urllib.request import Request

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan

ENTRY=Path(__file__).resolve()
PARENT='routine-run-7mgp841c-1795702759145130400'
EXPECTED='4c90c18d8fa872f1542574f05b77d0ebfdae605f03b2f5f11ad8b3035c7ac2b9'
OUT=ROOT/'tests/gpt5/result/b39_color_prefix_audit_v1'
METHOD='b39-color-prefix-format.v1'
COLORS='红蓝绿黄黑白'


def run(client):
    checked_dir(OUT,24*2**20,operation='核查已归档的自由生成前缀')
    source=client.request('/runs/'+PARENT)
    proof=client.request('/runs/'+PARENT+'/receipt?verify=true')
    if proof['receipt_sha256']!=EXPECTED or not proof['readback_verified']:
        raise ValueError('Parent revision changed')
    exact=client.request('/runs?'+urlencode(dict(method=METHOD,limit=20)))
    save(OUT/'method-query.json',dict(total=exact['total'],matches=[r['id'] for r in exact['items']]))
    rules=dict(parent=PARENT,receipt=EXPECTED,block=39,unit=16269,window=6,colors=COLORS,
        exposure='Retrospective. The exact-answer failures and example strings were inspected before this audit. No additional independent families.',
        decision='Keep frozen exact/EOS quality flags. Descriptively classify observed text as exact, first visible color matches, first visible color differs, or none of the six declared color characters. A color character within a prefix is lexical evidence only. When EOS is absent, later tokens are unknown. Do not run inference, extend answers or reopen the branch intervention gate.',
        pair='Pair caption and review on family, target, rival, palette and source assignment. Count both full and truncated outputs. Never treat both wordings as distinct families.')
    old=source['plan']
    plan=old|dict(title='同一纸偶原题的六 token 内颜色与作答格式',objective='字幕问法的严格失败中，有多少已输出目标色、有多少仍未出现色词？',
       principle='只读中心逐题存档，核验模型分词器、完整输出字符串与首个色字出现的生成步，和同家族核对问法配对。',
       hypothesis='在已见的字幕失败中，前缀含目标色与预算内未出现色词可能同时存在。',
       alternatives='先出现其他颜色、或在已记录步数内结束且未给正确色。',criteria=rules['decision']+' '+rules['pair'],
       analysis=dict(method_version=METHOD,scoring_sha256=digest(rules),code_sha256=file_sha(ENTRY),
          selection=rules,required_artifact_roles=['case_results','questions','results']),
       entrypoint_sha256=file_sha(ENTRY),execution_args=['analyze'])
    validate_plan(plan)
    rid='b39-color-format-'+digest(plan)[:22]
    if (OUT/'plan.json').exists() and json.loads((OUT/'plan.json').read_bytes())!=plan:
        raise ValueError('Prior frozen analysis differs')
    save(OUT/'plan.json',plan)
    if exact['total']:
        if any(r['id']==rid and r['archive_state']=='server_verified' for r in exact['items']):
            return
        raise ValueError('Existing exact method needs review')
    pf=client.preflight(plan);save(OUT/'preflight.json',pf)
    if not any(m['run_id']==PARENT and m['suggestion']=='reuse_acquisition' for m in pf['matches']):
        raise ValueError('Missing existing source acquisition')
    reason='复用六步自由生成记录，首次逐题区分已经输出的目标色、其他颜色和截断前未见色，并与同一家族的核对问法配对。不追加模型计算。'
    save(OUT/'registration.json',client.start(pf,rid,'analysis_only',reason,PARENT))
    dest=checked_dir(OUT/rid,24*2**20,operation='保存格式复核')
    def get_object(name):
        art=next(a for a in proof['artifacts'] if a['name']==name)
        with client.http.open(Request(client.base+'/api/test-archive/objects/'+art['sha256'],headers=client.auth),timeout=60) as resp:
            data=resp.read(art['size']+1)
        if len(data)!=art['size'] or hashlib.sha256(data).hexdigest()!=art['sha256']:
            raise ValueError('Source object differs: '+name)
        return data
    shutil.copyfile(ENTRY,dest/'test.py');save(dest/'protocol.json',plan)
    save(dest/'reproducibility.json',dict(parent=PARENT,receipt=EXPECTED,code_sha=file_sha(ENTRY)))
    rows=[];report=dict(run_id=rid,source_run=PARENT,source_receipt=EXPECTED,state='failed',scope=rules['exposure'])
    with (dest/'output.log').open('w',encoding='utf-8') as log:
        try:
            qdata=get_object('questions.jsonl');(dest/'questions.jsonl').write_bytes(qdata)
            questions={q['case_id']:q for q in map(json.loads,qdata.splitlines())}
            scores=get_object('case_results.jsonl')
            from tokenizers import Tokenizer
            sys.path.insert(0,str(ROOT/'tests/glm5'))
            from long_color_binding import MODEL
            token_file=MODEL/'tokenizer.json'
            if file_sha(token_file)!=old['acquisition']['tokenizer_sha256']:
                raise ValueError('Tokenizer hash differs')
            tokenizer=Tokenizer.from_file(str(token_file))
            counts=defaultdict(Counter);pairings=defaultdict(dict)
            for r in map(json.loads,scores.splitlines()):
                case=r['case_id'];q=questions[case];ids=r['free_token_ids'];expected=r['target'];frame=r['frame']
                text=tokenizer.decode(ids,skip_special_tokens=True).strip()
                if not (1<=len(ids)<=6 and ids[0]==r['actual_token_id'] and text==r['free_text'] and
                        r['run_id']==PARENT and q['prompt']==r['input'] and q['expected']==expected):
                    raise ValueError('Original response identity differs: '+case)
                first=next((c for c in text if c in COLORS),None)
                step=next((i for i in range(1,len(ids)+1) if any(c in COLORS for c in tokenizer.decode(ids[:i]))),None)
                exact_answer=r['free_ended'] and text in (expected,expected+'色')
                if exact_answer!=r['free_correct']:
                    raise ValueError('Original strict score changed')
                category='exact' if exact_answer else ('no_color' if first is None else 'first_target' if first==expected else 'first_other')
                item=dict(case_id=case,run_id=rid,source_run=PARENT,family_id=r['family_id'],frame=frame,
                    source_file=r['source_file'],native_row=r['native_row'],target=expected,rival=r['rival'],position=r['position'],token_id=r['token_id'],
                    input=q['prompt'],output=text,free_token_ids=ids,ended=r['free_ended'],correct=exact_answer,
                    first_color=first,step=step,category=category,source_missing=r['missing'],
                    counterexample=None if exact_answer else '未通过原严格完整作答门')
                rows.append(item);stats=counts[frame];stats[category]+=1;stats['total']+=1
                stats['ended']+=int(r['free_ended']);stats['censored']+=int(not r['free_ended'])
                if frame in ('caption','review'):
                    group=pairings[(r['family_id'],q['palette'],q['arm'])]
                    if frame in group:raise ValueError('Duplicate frame in pair')
                    group[frame]=item
            assert len(rows)==len(questions)==len({r['case_id'] for r in rows})==288 and len(pairings)==128
            pairgrid=Counter()
            for peers in pairings.values():
                c,v=peers['caption'],peers['review']
                assert (c['target'],c['rival'])==(v['target'],v['rival'])
                pairgrid[c['category']+' / '+v['category']]+=1
            report.update(state='completed',groups=counts,paired=dict(pairgrid),pairs=len(pairings),
                independent_confirmation_families=len({p[0] for p in pairings}),new_families=0)
            print('逐题文本与首 token、分词器和原严格评分一致，已配对两问法。',file=log)
        except Exception as exc:
            report['error']=repr(exc);print(repr(exc),file=log)
    with (dest/'case_results.jsonl').open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    save(dest/'conclusion.json',report)
    roles={'test.py':'script','protocol.json':'protocol','reproducibility.json':'reproducibility','output.log':'log',
           'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results'}
    save(dest/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in roles.items() if (dest/k).exists()]))
    ack=client.submit(rid,dest/'archive-files.json',report['state'],json.dumps(report,ensure_ascii=False))
    if not ack['readback_verified'] or ack['manifest_sha256'] is None:raise ValueError('Archive incomplete')
    art=next(a for a in ack['artifacts'] if a['role']=='case_results')
    with client.http.open(Request(client.base+'/api/test-archive/objects/'+art['sha256'],headers=client.auth),timeout=60) as resp:
        if resp.read(art['size']+1)!=(dest/'case_results.jsonl').read_bytes():raise ValueError('Returned analysis differs')
    save(OUT/'closeout.json',dict(run=rid,receipt=ack['receipt_sha256'],parent=PARENT,state=report['state'],
         evidence=ack['evidence_status'],path=str(dest),case_sha256=art['sha256'],artifacts=len(ack['artifacts'])))
    print(json.dumps(report,ensure_ascii=False))
    if report['state']!='completed':raise RuntimeError(report['error'])


if __name__=='__main__':
    run(Client(token_file=Path(sys.argv[1])))
