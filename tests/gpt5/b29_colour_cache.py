"""Register the fixed-first-token B29/H14 cache experiment before running CUDA."""
from datetime import datetime,timezone
import hashlib
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from b39_colour_continuation import ROOT,R,D as PRIOR,FILES,Client,read,rows,write_rows,save,digest,file_sha,checked_dir,validate_plan,runtime_identity

D=R/'b29_colour_cache_v1'
SRC=R/FILES['native'][0]
METHOD='unaided-b29-same-first-kv-colour.v1'
TITLE='首词相同时 B29/H14 从物名的读取能否经键值缓存改变第二词预测'
WHY='补测已过来源分差门的绿物名第二问和三格对照，固定首 ID 后在原模型中移植、恢复后十层提示末位 K/V，核对整个第二词词表和匹配旋转。'
KINDS=['native','head','rotate','physical']
MODES=['native','noop','head_full','rotate_full','head_cache','rotate_cache','restored','native_cache']
RULE=dict(material='Reuse all 39 known senses x two original English bare-completion frames from Phase 3555. No changes to candidates, prompt, tokenization or photo labels. All four parent arms have the same first token. Primary green frame=1 (27 senses) is the only previously qualified cell; other 3 are descriptive controls. Fixed deterministic SHA256 on sense inside primary: 9 audit and 18 within-study held-out, all exposed in the prior work. No tuning or untouched-family claim.',
    calibration='First step 12x64 BF16 original mask. For each question require same four unrestricted first argmax IDs and eleven pooled scores within 1e-5 against archived values, measured B29 displacement norms within 1e-4, dose >=.01 and ratio within [.90,1.10], restored all-vocabulary logits exact. Head 29/14 query at prompt-last masks only the noun tokens; same-head physical reset, signed rotation of its actual residual displacement. All past visible KV outside the one receiver at B30..39 must remain identical, exact stored physical reset there.',
    design='Keep all arms at the same first generated ID. Repeat native fixed 12x64 on prompt + first, now receiver at -2; recompute full head-edited and rotated prefix as independent extended-layout references. Separately transplant only the first-pass true post-RoPE K and raw V of B30..39 at -2 in a pristine path; downstream states at new token evolve normally. Restore native K/V in a recipient after assignment of the head cache, no-op self assignment, two-pass native-cache transfer. A true intervention is only at B29 on prompt last; no masking at the generated position. Compare original vs extended cache coordinates and report layout mismatches.',
    gate='Require shared first-ID and archived controls to pass before testing that question. Compare second-step native top and runner IDs/logits with Phase 3555. For paired primary inference require equality of normal/no-op/restored/first-pass native-cache second vocabulary and direct full path versus corresponding cache transplant for both head and rotation. Invalid cases stay visible, excluded from effect. If fewer than 80% and 12 nouns in either primary whole or held-out cell, no claim for that cell; require both minimums. Counts of numerical changes separate from semantic changes.',
    endpoint='Natural-log KL(Pnative||Parm), full vocabulary from BF16 logits evaluated float64. Head specificity E=KL(head cache) minus KL(matched rotated cache). For both the entire historical green frame 1 and its 18 held-out nouns, require median E>0, fraction E>0 over 1/2, and lower two-sided 99.9% noun-bootstrap bound on mean E (80,000 resamples, seed 3249) above max(1e-6 nat, largest observed sham/restore KL in that panel). Distinguish existence of an exact distribution change under the intervention, source selectivity versus rotation, and unrestricted top-token flips. Count exact ties separately. Colour-group and punctuation mass changes are descriptive, no colour-memory or complete-answer claim. Retain actual next and competing tokens, per-layer K/V and visible position; no 32-step rerun.',
    budget='One local BF16 CUDA job, two layer-streamed sweeps, at most 1.5 GiB new project data, 20 GiB reserve; chunked retention of three unique full-vocabulary fields and true ten-layer cache values. Dependent controls are bitchecked and their residual errors recorded.')
def search(token):
    checked_dir(D,1536*2**20,operation=TITLE)
    c=Client(token_file=token);hist=[]
    for field,term in [('method',METHOD)]+[('q',x) for x in ('缓存','B29/H14','第二词','相同首词','等幅旋转','绿灰','键值恢复')]:
        r=c.request('/runs?'+urlencode({field:term,'limit':100}))
        hist.append(dict(field=field,term=term,total=r['total'],items=[(v['id'],v['plan']['title']) for v in r['items']]))
    refs={}
    for key,path,rid in [('head',SRC,FILES['native'][1]),('second',PRIOR,read(PRIOR/'closeout.json')['run'])]:
        proof=c.request('/runs/'+rid+'/receipt?verify=true')
        assert proof['readback_verified']
        files={a['name']:a['sha256'] for a in proof['artifacts']}
        for n in (('questions.jsonl','case_results.jsonl','conclusion.json','protocol.json','frozen-candidates.json','heldout-native.npz') if key=='head' else ('questions.jsonl','branches.jsonl','case_results.jsonl','protocol.json','next-history.json')):
            assert file_sha(path/n)==files[n]
        refs[key]=dict(id=rid,receipt=proof['receipt_sha256'],files=files)
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),previous=read(PRIOR/'next-history.json'),queries=hist,parents=refs,added=WHY))
    print([(v['term'],v['total']) for v in hist],flush=True)

def register(token):
    h=read(D/'history.json');assert not h['queries'][0]['total'] or (D/'registration.json').is_file()
    if (D/'registration.json').exists():return print(read(D/'registration.json')['id'])
    q0=rows(PRIOR/'questions.jsonl');src={r['case_id']:r for r in rows(SRC/'case_results.jsonl') if r.get('restored')}
    branches={(b['case_id'],b['first']):b for b in rows(PRIOR/'branches.jsonl')}
    old=read(SRC/'conclusion.json');names=old['arms']
    gates={k:v['passed'] for k,v in old['cells'].items() if k.endswith('-head-head_ctrl')}
    assert [k for k,v in gates.items() if v]==['green-1-head-head_ctrl']
    primary=sorted([q['sense'] for q in q0 if q['expected']=='green' and q['frame']==1],key=lambda s:hashlib.sha256(('b29-cache-3249/'+s).encode()).hexdigest())
    assert len(set(primary))==27
    cases=[]
    for q in q0:
        r=src[q['case_id']];a={}
        for key,prev in zip(KINDS,('native','head','head_ctrl','physical')):
            j=names.index(prev);a[key]=dict(top=r['top'][j],scores=r['scores'][j]);assert r['top'][j]==r['top'][0]
        b=branches[r['case_id'],r['top'][0]]
        assert r['input']==q['prompt'] and len(b['steps'])>=1
        cases.append({k:q[k] for k in ('case_id','sense','noun','prompt','input_ids','span','expected','frame')}|dict(first=r['top'][0],archived=a,doses=r['doses']['head'],second=b['steps'][0],panel=('holdout' if q['sense'] in primary[9:] else 'audit') if q['frame']==1 and q['expected']=='green' else 'control'))
    assert len(cases)==78
    write_rows(D/'questions.jsonl',cases);save(D/'frame.json',dict(primary=primary,gates=gates,rules=RULE))
    deps={s:file_sha(ROOT/s) for s in ('tests/gpt5/b29_colour_cache.py','tests/gpt5/b29_cache_native.py','tests/gpt5/b29_cache_metrics.py','tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py')}
    p=read(SRC/'protocol.json');qh=file_sha(D/'questions.jsonl');entry=file_sha(Path(__file__))
    plan=p|dict(title=TITLE,objective=WHY,criteria=RULE['gate']+' '+RULE['endpoint'],principle=RULE['design'],hypothesis='物名来源阻断在首词固定后仍经后继缓存改变第二步分布；其效应比同剂量旋转强。',alternatives='变化可能仅源于有限精度或任意同幅改变；首选词可能保持相同。',entrypoint_sha256=entry,execution_args=['collect'],
       dataset=p['dataset']|dict(id=METHOD,revision='1',case_count=78,questions_file_sha256=qh,content_sha256=qh,exposure=RULE['material'],split_manifest_sha256=file_sha(D/'frame.json')),
       acquisition=p['acquisition']|dict(inputs_sha256=digest([r['input_ids']+[r['first']] for r in cases]),questions_file_sha256=qh,code_sha256=digest(deps),entrypoint_sha256=entry,environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],batch=12,width=64,greedy=True,max_new_tokens=2),capture=dict(layers=list(range(29,40)),targets=['B29/H14'],readouts=['last prompt token','first generated token'],boundary=RULE['design'])),
       analysis=dict(method_version=METHOD,selection=RULE|dict(versions=deps,receipts=[v['receipt'] for v in h['parents'].values()]),code_sha256=digest(deps),scoring_sha256=deps['tests/gpt5/b29_cache_metrics.py'],required_artifact_roles=['native_field','questions','case_results','results']))
    validate_plan(plan);save(D/'protocol.json',plan)
    c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf);assert all('same_analysis_key' not in v['reasons'] for v in pf['matches'])
    reg=c.start(pf,'b29-same-first-'+digest(plan)[:18],'new_acquisition',WHY);save(D/'registration.json',reg);shutil.copyfile(Path(__file__),D/'test.py')
    print(reg['id'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='collect':
        from b29_cache_native import collect
        collect()
    else:{'search':search,'register':register}[sys.argv[1]](sys.argv[2])
