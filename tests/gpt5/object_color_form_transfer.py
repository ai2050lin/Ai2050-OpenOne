"""Freeze and test colour source transfer in an explicit lowercase value field."""
from collections import Counter, defaultdict
from functools import partial
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch
from urllib.parse import urlencode
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').exists())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import object_color_source_transfer as S
from object_color_source_view import build
from real_object_color_material import COLORS,write_lines
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,runtime_identity,save
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan
from long_color_binding import checked_model_snapshot

B=S.B
ENTRY=ROOT/'tests/gpt5/object_color_form_transfer.py'
OUT=S.OUT.parent/'object_color_form_transfer_v2'
METHOD='b39-object-color-source-form.v2'
NEW_PARTS={
    'zucchini':'outer skin of a fresh unpeeled zucchini','pea':'surface of a fresh shelled garden pea',
    'christmas tree':'needles of a living, undecorated christmas tree','palm tree':'healthy leaflets of a palm tree',
    'jade':'body of a polished natural jade stone','kiwi':'cut flesh of a ripe ordinary kiwi fruit',
    'lizard':'back of a living adult lizard','willow':'healthy summer leaves of a willow',
    'lime (fruit)':'outer rind of a fresh market lime fruit','houseplant':'upper face of a healthy houseplant leaf',
    'asparagus':'surface of a fresh asparagus spear','artichoke':'outer bracts of a fresh artichoke',
    'herb':'leaves of a fresh culinary herb','sink':'bowl of a plain stainless steel kitchen sink',
    'tin can':'bare exterior of an unlabeled tin can','dagger':'bare metal blade of a dagger',
    'ladder':'frame of an unpainted metal ladder','seal':'dry fur of an adult seal',
    'steel':'surface of an unpainted piece of steel','wheelchair':'bare metal frame of a wheelchair',
    'pizza cutter':'bare metal wheel of a pizza cutter','scissors':'bare metal blades of a pair of scissors',
    'koala':'back fur of an adult koala','skyscraper':'exterior of an ordinary skyscraper in daylight',
    'nail clipper':'bare metal body of a nail clipper','fork':'surface of an unpainted metal fork',
    'nail (construction)':'bare steel shaft of a construction nail','sword':'bare metal blade of a sword',
    'chisel':'bare metal blade of a chisel','seat belt':'woven strap of a car seat belt',
    'coin':'surface of an ordinary circulation coin'}
FORMAT=('Enter the field value only. Use exactly one basic English color word in lowercase. '
        'The database accepts only the letters a through z. Do not add punctuation, including a period, '
        'or any spaces, quotation marks or other text. Stop immediately after the word.')
RULES=dict(selection='All previously unused (in the source-transfer discovery) CoDa Single green/gray object IDs enter this pilot, with a specified part/state. Isolated noun probes in Phase 3136 are known; no novel ontology or unexposed pretraining is claimed. The prospectively frozen 20 photo names were never run in either source condition; this new protocol uses a new form for them only after its own discovery gate. The previous protocol is closed. Photo and CoDa references describe whole classes and can differ from particular parts/material names.',
    gate='Same 48 original gates: 2 reference colours x 2 question forms x 2 positions x (5 arms plus conflicting-card pair). Each cell n>=8; >=75% must strictly match; on conflicting cards both questions must jointly match on >=75% of nouns. Strict response is the exact target in lowercase (gray/grey), immediately followed by EOS within 12 unconstrained greedy tokens, no trimming, punctuation or extra text. Fail discovery: no held forward. Fail held: no edits. No per-object filtering. Equal success threshold in every intended cell.',
    secondary='Prospectively separate lowercase letters-only single-field format (even if colour differs), and lexical choice (one alphabetic word optionally followed by one period, casefold; gray/grey only). No mapping of silver to gray. Report typed value errors, repeated noun counts, and independent reference limitations separately. No alternate score opens holdout or edits.',
    intervention='At the same final prompt position, block the unchanged 32-unit B39 green group. Primary roles: same real-green objects in usual-empty and card-same probes, and distinct real-gray objects assigned studio green in card-opposite. Margin M=logsumexp(green token variants) minus logsumexp(gray/grey variants). E=M(control) - M(block). Actual BF16 displacement >=0.01, both signed rotate and equal-size prior white group scaled to dose ratios 0.90..1.10; physically restore native activations before same-shape down_proj and require identical residual and all vocab logits. For every role x two frames x two positions require >=8 and >=80% of nouns dose-matched and both 99% noun-bootstrap lower bounds >0. Report matched subset, norm, logits and native full restore; never infer unique circuitry or colour-only selectivity. B39/U16269 separately observed G/U/A only; no new sites chosen.')


def versions():
    return S.versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}


def history(token):
    checked_dir(OUT,3*2**30,operation='中心查重及表单试验空间核对')
    client=Client(token_file=token);result=[]
    for query in [dict(method=METHOD),dict(method='b39-object-color-naming-context.v1'),dict(method='object-color-source-final-period-audit.v1'),dict(q='常识色'),dict(q='表单'),dict(target='B39/U16269')]:
        data=client.request('/runs?'+urlencode(query|dict(limit=40)))
        result.append(dict(query=query,total=data['total'],items=[{k:r.get(k) for k in ('id','state','archive_state','source_run_id','reason')}|dict(title=r['plan']['title']) for r in data['items']]))
    save(OUT/'center-history.json',dict(queries=result,parent=B.read(S.OUT/'closeout.json'),period=B.read(S.OUT/'period-audit/closeout.json')))
    print([(r['query'],r['total']) for r in result],flush=True)


def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,3*2**30,operation='表单发现与留出材料冻结')
    hist=B.read(OUT/'center-history.json')
    assert hist['queries'][0]['total']==0 and all(r['total'] for r in hist['queries'][1:3])
    prior=B.read(S.OUT/'plan.json');tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True)
    allrows=B.rows(B.OUT/'model-objects.jsonl');previous={n for v in S.PILOT.values() for n in v}
    fresh={q['noun']:q for q in allrows if q['source']=='CoDa' and q['group']=='Single' and COLORS[int(np.argmax(q['label']))] in ('green','gray') and q['noun'] not in previous}
    assert set(fresh)==set(NEW_PARTS) and not set(NEW_PARTS)&{n for v in S.HOLDOUT.values() for n in v}
    panel={col:{n:NEW_PARTS[n] for n,q in fresh.items() if COLORS[int(np.argmax(q['label']))]==col} for col in ('green','gray')}
    # Reuse field selection, exact source pairing and the photo identity checks from the first protocol.
    with patch.object(S,'PILOT',panel):
        qs=S.material(tok)
    for q in qs:
        old=q['prompt'];prompt=old.rsplit('\n',1)[0]+'\n'+FORMAT
        chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids=tok.encode(chat,add_special_tokens=False)
        for span in (q['object_span'],q['card_span']):
            assert all(ids[j]==q['input_ids'][j] for j in span)
        assert len(ids)+S.CAP<=S.WIDTH
        q.update(prompt=prompt,actual_input=chat,input_ids=ids,case_id='form-'+q['case_id'])
    qp=OUT/'questions.jsonl';write_lines(qp,qs);sha=file_sha(qp);v=versions();prev=prior['analysis']['selection']
    selection=RULES|dict(candidates=prev['candidates'],choices=prev['choices'],versions=v,source_receipt=hist['parent']['receipt'],period_receipt=hist['period']['receipt'],prior_search=file_sha(OUT/'center-history.json'))
    p=prior|dict(title='真实物体颜色的无标点表单：常识与档案选源的严格校准及末层绿色写入',objective='明确表单格式后，Qwen 是否在新物体上按来源独立选色，且对实物与复制品复用 B39 末层绿色组？',
        principle=RULES['secondary'],criteria=RULES['gate']+' '+RULES['intervention'],hypothesis='新表单稳定地给出直接结束的正确颜色词，绿色写入可跨指定来源复用。',
        alternatives='额外标点、银灰等色名差别、来源混淆、样本或因果对照不足均可分别失败。',
        dataset=prior['dataset']|dict(id='object-color-source-form-values',revision='2',case_count=len(qs),content_sha256=sha,questions_file_sha256=sha,
            split_manifest_sha256=digest([(q['family_id'],q['cohort']) for q in qs]),exposure=RULES['selection']),
        acquisition=prior['acquisition']|dict(questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in qs]),code_sha256=digest(v),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity())),
        analysis=dict(method_version=METHOD,selection=selection,code_sha256=digest(v),scoring_sha256=digest(selection),required_artifact_roles=['native_field','questions','case_results','results']),
        entrypoint_sha256=file_sha(ENTRY))
    validate_plan(p);save(OUT/'plan.json',p);print(len(qs),[(col,len(v)) for col,v in panel.items()],digest(p),flush=True)


def score(rows):
    counts=defaultdict(Counter);errors=Counter()
    for r in rows:
        text=r['output'];target=r['expected'];ended=r['eos']
        spellings=('gray','grey') if target=='gray' else (target,)
        strict=ended and text in spellings
        r['correct']=strict;r['format_ok']=bool(ended and re.fullmatch('[a-z]+',text))
        word=text.casefold().removesuffix('.') if re.fullmatch(r'[A-Za-z]+\.?',text) else None
        r['lexical_correct']=bool(ended and word in spellings)
        r['counterexample']=None if strict else ('format' if r['lexical_correct'] else 'reference mismatch or other text')
        for group in ['all',r['source']+'/'+r['card'],r['color']+'/'+r['source']+'/'+r['card']]:
            d=counts[group];d['n']+=1;d['strict']+=strict;d['format']+=r['format_ok'];d['lexical']+=r['lexical_correct']
        if not strict:errors[(r['noun'],text)]+=1
    gate=S.evaluate(rows)
    second={}
    for key in ('format_ok','lexical_correct'):
        # Jointly score both members of the same opposite-card pair.
        second[key]=S.evaluate([r|dict(correct=r[key]) for r in rows])
    return gate,dict(counts=counts,secondary_gates=second,errors=[dict(noun=k[0],word=k[1],n=n) for k,n in errors.items()])


def edits(m,chunks,records,s):
    # First use the fixed native intervention on implicit-green and conflicting-green roles.
    first=S.intervene(m,chunks,records,s)
    # Apply precisely the same intervention to matching green cards. Only the analysis selectors
    # in a local metadata copy are remapped; the tensors and actual question identity stay intact.
    selected={r['case_id'] for r in records if r['color']=='green' and r['source']=='card' and r['card']=='same'}
    def select(q):return q|dict(card='opposite' if q['case_id'] in selected else 'inactive')
    views=[c|dict(rows=[select(q) for q in c['rows']]) for c in chunks]
    derived=[select({k:v for k,v in r.items() if k!='intervention'}) for r in records]
    extra=S.intervene(m,views,derived,s)
    byid={r['case_id']:r for r in records}
    for r in derived:
        if r['case_id'] in selected:byid[r['case_id']]['intervention']=r['intervention']
    cells={'existing/'+k:v for k,v in first['cells'].items()}|{'matching/'+k:v for k,v in extra['cells'].items()}
    return dict(cells=cells,passed=len(cells)==24 and all(v['passed'] for v in cells.values()))


def collect():
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=B.rows(qp);plan=B.read(qp.parent/'protocol.json');s=plan['analysis']['selection']
    rid=B.read(qp.parent/'review.json')['server_run_id'];w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='真实物体表单值采集')
    assert rid and s['versions']==versions() and file_sha(qp)==plan['dataset']['content_sha256'] and digest(plan)==B.read(qp.parent/'preflight.json')['plan_sha256']
    checked_model_snapshot();arts={'sources.zip':'script'};records=[];report=dict(run_id=rid,state='running',gates={},details={},causal=None)
    def flush():
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in arts.items()]))
        write_lines(w/'case_results.jsonl',records);save(w/'conclusion.json',report)
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for file in versions():z.write(ROOT/file,file)
        z.write(OUT/'center-history.json','center-history.json')
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        m=Engine()
        try:
            for stage in ('discovery','held'):
                cur=[q for q in qs if q['cohort']==stage];chunks,answers,n=S.strict_generate(m,cur,s,w)
                gate,details=score(answers);report['gates'][stage]=gate;report['details'][stage]=details;arts[n]='native_field';records.extend(answers);flush()
                if not gate['passed']:break
                if stage=='held':report['causal']=edits(m,chunks,records,s)
                del chunks
        finally:m.close()
    measured={r['case_id'] for r in records};failed=next((k for k,v in report['gates'].items() if not v['passed']),None)
    for q in qs:
        if q['case_id'] not in measured:
            records.append({k:q[k] for k in ('case_id','family_id','cohort','noun','part','frame','position','source','card','expected','color')}|
                dict(input=q['prompt'],missing='Discovery gate failed; held-out form was never run'))
    for r in records:
        r['run_id']=rid
        if 'intervention' not in r:r['missing_intervention']='Failed '+failed+' joint behavioral gate' if failed else 'Outside frozen intervention roles'
    report.update(state='completed',prepared=len(qs),measured=len(measured),eos=sum(r.get('eos',False) for r in records),
        strict=sum(r.get('correct',False) for r in records),edited=sum('intervention' in r for r in records),stopped_at=failed)
    build(w,records,qs,s['candidates']['units']+[16269]);arts['object-source-3d.html']='derived';flush()


if __name__=='__main__':
    if sys.argv[1]=='history':history(Path(sys.argv[2]))
    else:{'freeze':freeze,'collect':collect}[sys.argv[1]]()
