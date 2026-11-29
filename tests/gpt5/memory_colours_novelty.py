"""Assess the candidate-pair ceiling from the original human Memory Colors Table 5."""
from collections import Counter, defaultdict
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from zipfile import ZipFile
import hashlib
import random
import re
import shutil
import sys

from unaided_colour_answer_audit import OUT as AUDIT
from unaided_request_pilot import ROOT,Client,checked_dir,digest,file_sha,lines,read,save,validate_plan,write_lines,runtime_identity
from within_class_colour import COLORS,WN_SHA,OUT as WORDNET,normalized,taxonomy

OUT=AUDIT.parent/'memory_colours_fresh_capacity_v1'
ORIGINAL='https://aclanthology.org/2021.blackboxnlp-1.10.pdf'
ENTRY=ROOT/'tests/gpt5/memory_colours_novelty.py'
METHOD='human-memory-colors-table5-fresh-pairs-bound.v1'
WHY='核对 Memory Colors 作者表 5 与已实测英文物名的重合，检验能否提供足够未曝光、同类异色且有真实别名的独立物对。'
SURVEYS=[AUDIT.parent/'routine-work'/d for d in ('run-8gjenu06','run-atdtix1h')]
FIELDS=['questions.jsonl','case_results.jsonl']
RULE=dict(source='Use all 109 indexed entries from Norlund, Hagström & Johansson (2021), ACL Anthology DOI 10.18653/v1/2021.blackboxnlp-1.10, Table 5. Human typical colour by agreement of at least eight of eleven. Keep publisher PDF hash and page. Normalize grey to gray. No individual vote counts inferred. No images or descriptors shown to any model.',
    comparison='Use exact full normalized object names in the two pre-existing archived actual Qwen colour surveys, only when the actual case has model output or generated token IDs. Case-fold, map punctuation, underscores and hyphens to spaces; no singularization or substring matching for the initial optimistic ceiling. These two surveys alone suffice to falsify the prespecified material capacity if fewer than 48 literal-name candidates remain. Shared exact spelling disqualifies for this task, not all scientific uses. Do not examine any sealed outcomes.',
    further='A second (stricter) filter drops overt colour cues and any candidate that is a normalized lemma of a previously measured, explicitly identified WordNet noun sense, or shares spelling with any remaining entry. Preserve the source descriptor, names, reasons and indices. Unattested sense, alternate-English-name and family links remain unverified. Never assume absence of a name in two surveys means new to the full project.',
    gate='Confirmation would require 24 disjoint same-category different-colour pairs from fresh identities, with genuinely attested same-sense alternative names, no shared family across pairs and at least 3 reference colors. Before checking fine relations, an upper bound for disjoint different-colour pairs of any kind is min(floor(N/2),N-max_colour_count). If that bound is below 24 in the literal-name screen, this source cannot support the specified design alone. If it is above threshold, further exact exposure/identity/alias/family checks are prerequisites; passing an upper bound cannot authorize a GPU run. Report both exact and stricter counts, repeated or contradictory colours across sources if available. All scores here are properties of external material, no model performance or mechanism claim.')

def history_source(token):
    checked_dir(OUT,64*2**20,operation='人类典型色材料核对')
    cl=Client(token_file=token);q=[]
    for k,t in [('method',METHOD),('q','Norlund'),('q','Memory Colors'),('q','未测物名'),('q','无档案')]:
        x=cl.request('/runs?'+urlencode({k:t,'limit':18}))
        q.append(dict(term=t,total=x['total'],matches=[(r['id'],r['plan']['title']) for r in x['items']]))
    receipts={}
    for folder in [*SURVEYS,AUDIT]:
        old=read(folder/'server-receipt.json')
        receipt=cl.request('/runs/'+old['run_id']+'/receipt?verify=true')
        assert receipt['receipt_sha256']==old['receipt_sha256'] and receipt['readback_verified']
        h={r['name']:r['sha256'] for r in receipt['artifacts']}
        needed=FIELDS if folder in SURVEYS else ['conclusion.json','protocol.json']
        assert all(file_sha(folder/n)==h[n] for n in needed)
        receipts[folder.name]=dict(run=old['run_id'],receipt=old['receipt_sha256'],files={n:h[n] for n in needed})
    save(OUT/'history.json',dict(queries=q,parents=receipts,new_validation=WHY));print([(v['term'],v['total']) for v in q],flush=True)
    assert q[0]['total']==0
    with urlopen(Request(ORIGINAL,headers={'User-Agent':'AI2050 research archive'}),timeout=45) as f:
        raw=f.read(12*2**20+1)
        assert f.status==200 and raw.startswith(b'%PDF') and len(raw)<=12*2**20
    (OUT/'publisher.pdf').write_bytes(raw)
    save(OUT/'source.json',dict(url=ORIGINAL,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),source='ACL Anthology, Table 5',downloaded=datetime.now(timezone.utc).isoformat()))

def register(token):
    prev=read(AUDIT/'protocol.json');source=read(OUT/'source.json');hist=read(OUT/'history.json')
    assert source['sha256']==file_sha(OUT/'publisher.pdf') and file_sha(WORDNET/'wordnet.zip')==WN_SHA
    qs=[dict(case_id=str(i),source=source['url'],table=5,index=i) for i in range(1,110)]
    write_lines(OUT/'questions.jsonl',qs);sha=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY)
    material=ENTRY.with_name('memory_colours_novelty_measure.py');deps=digest([code,file_sha(material)])
    acq=dict(model_id='ACL Memory Colors human norms and two archived Qwen exposure inventories; CPU only',model_snapshot=digest(hist['parents']|{'human_source':source['sha256']}),
        tokenizer_sha256=WN_SHA,questions_file_sha256=sha,inputs_sha256=digest([sha,source['sha256'],hist['parents']]),entrypoint_sha256=code,
        code_sha256=deps,environment_sha256=digest(runtime_identity()),generation=dict(model_forward=False),seed=3197,precision='exact source and integer counts',
        capture=dict(readouts=['source row','literal previous name','synset alias','reference colour'],layers=['external material'],boundary='candidate identities only; no native field'))
    plan=prev|dict(title='作者人类典型色材料能支持多少个新物名异色对？',objective=WHY,hypothesis='109 项中能留下足够新物名组成 24 个同类异色且别名有依据的物对。',alternatives=RULE['further'],criteria=RULE['gate'],principle=RULE['comparison'],entrypoint_sha256=code,execution_args=['analyse'],
        dataset=dict(id=METHOD,revision=source['sha256'],content_sha256=sha,case_count=len(qs),questions_file_sha256=sha,split_manifest_sha256=digest(list(range(1,110))),exposure=RULE['comparison']),
        acquisition=acq,analysis=dict(method_version=METHOD,code_sha256=deps,scoring_sha256=digest(RULE),selection=dict(rules=RULE,source=source,history=file_sha(OUT/'history.json'),material_code=file_sha(material)),required_artifact_roles=['questions','results','evidence','case_results']))
    validate_plan(plan);save(OUT/'protocol.json',plan);cl=Client(token_file=token);p=cl.preflight(plan);save(OUT/'preflight.json',p)
    assert not any('same_analysis_key' in r['reasons'] for r in p['matches'])
    reg=cl.start(p,'memory-colours-names-'+digest(plan)[:16],'new_acquisition',WHY,read(AUDIT/'closeout.json')['run'])
    save(OUT/'registration.json',reg);shutil.copyfile(ENTRY,OUT/'test.py');print(reg['id'])

if __name__=='__main__':
    if sys.argv[1]=='history':history_source(sys.argv[2])
    elif sys.argv[1]=='register':register(sys.argv[2])
    elif sys.argv[1]=='analyse':
        from memory_colours_novelty_measure import measure
        measure()
