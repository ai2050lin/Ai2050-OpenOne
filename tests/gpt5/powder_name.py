"""Matched physical compositions, full chemical names and split water-count fields."""
from pathlib import Path
from urllib.parse import urlencode
from unittest.mock import patch
import os
import shutil
import sys
import hydrate_identity as identity
import hydration_colour as powder
from hydrate_identity import ROOT,MODEL,REF,GROUPS,FRAMES,fullname,Client,checked_dir,read,save,lines,write_lines,digest,file_sha
from hydration_colour import SITES,QUESTIONS

OUT=powder.OUT.parent/'powder_full_name_v1'
ENTRY=Path(__file__).resolve()
METHOD='powder-colour-full-name-versus-split.v1'
TITLE='同一粉末的完整化学名和分栏标识能否改变选色'
WHY='复用水数分栏与缺水数旧原场，在完全相同粉末问法中只补完整英文名，比较相同成分的两种指认方式及冗余水数。'
RULE=dict(design=WHY,split='Four exposed material identities. Use previously fixed two wordings for each salt, shared frame 1 and discovery-specific frame 2 or transfer-specific frame 3. This comparison is conditional replication on known salts and wordings, not blind entity generalization. Collect new full-name cases after archive preflight, never rerun the previously measured split controls.',
    scoring='Keep frozen Phase 3524 full natural answer scoring and physical references. Score only completed parsable responses entirely within admissible ranges. A correct switch requires two individually correct single hues which differ. A correct retention requires two correct endpoints with a shared hue. Tabulate raw text, token count, first output IDs and first-vs-full divergences. Blank-water D has no unique physical form and is used as shared response for context-specific comparisons. Missing or multiple hues make the empirical default ineligible.',
    prediction='With number held fixed, the full name C repairs the previously missed Cu and Co split responses A, without losing any previously correct endpoints. Full name without a redundant number B should likewise realize both true switches on both wordings and both true retentions. Per material require B and C both correct at both endpoints of both frames. For each changing salt require strictly positive repair of A errors in both B and C. Preserve sodium and magnesium on every pair. C / A and B / D isolate the name change; B / C isolates numeric cue at identical name. Report each frame separately, paired improvements and regressions, and equally-weighted salts.',
    gate='Distinguish within-material repair from original panel gate. Compare B/C on each frame with both salt-only and number-only empirical baselines and their fixed-answer oracle limits, requiring strict superiority and assessable controls as before. All materials and both old panels must pass for general result. One exposure or disagreement cannot open intervention. Original 24 independent identity pairs needed.',
    limits='Complete chemical names have different lengths and token spellings from base salt names. Neither hidden-state differences nor reparative free answers prove storage. All four materials previously exposed. One unspecified D per salt/frame is shared across the two hypothetical waters and is not two independent observations.')
def work():return Path(read(OUT/'work.json')['work'])

def history(token):
    checked_dir(OUT,4*2**30,operation='核对粉末完整化学名与分栏原场')
    client=Client(token_file=token);hits=[];parents={}
    for field,term in [('method',METHOD),*(('q',s) for s in ('完整化学名','分栏','水合物','结晶水','粉末','晶体','双向识别'))]:
        r=client.request('/runs?'+urlencode({field:term,'limit':60}))
        hits.append(dict(term=term,total=r['total'],items=[(x['id'],x['plan']['title']) for x in r['items']]))
    for d in (*powder.previous.PARENTS,powder.previous.work(),powder.work(),identity.work()):
        ack=read(d/'closeout.json');r=client.request('/runs/'+ack['run']+'/receipt?verify=true')
        assert r['readback_verified'] and not r['missing_core_roles'] and r['receipt_sha256']==ack['receipt']
        hh={a['name']:a['sha256'] for a in r['artifacts']};names=['protocol.json','questions.jsonl','case_results.jsonl','native.json']
        if d==powder.work():names+=['conclusion.json','native-answers.jsonl','material.json','hydration_score.py',*read(d/'native.json')['files']]
        if d==identity.work():names+=['conclusion.json','linked-colour.json']
        assert all(file_sha(d/n)==hh[n] for n in names)
        parents[ack['run']]=dict(work=ack['work'],receipt=ack['receipt'],hashes={n:hh[n] for n in names})
    save(OUT/'history.json',dict(queries=hits,parents=parents,increment=WHY,coverage='Verified open parents; prior lockboxes not opened, incomplete global text coverage.'))
    print([(x['term'],x['total']) for x in hits],flush=True)

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,4*2**30,operation='冻结四种盐的等价指认对照')
    h=read(OUT/'history.json');assert h['queries'][0]['total']==0
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);old={}
    for rid,src in h['parents'].items():
        for q in lines(ROOT/src['work']/'questions.jsonl'):old.setdefault(tuple(q['input_ids']),[]).append((rid,q))
    original=powder.work();base_run=read(original/'closeout.json')['run'];known={q['case_id']:q for q in lines(original/'questions.jsonl')}
    assert file_sha(ENTRY.with_name('hydration_score.py'))==h['parents'][base_run]['hashes']['hydration_score.py']
    assert all(v['identity_eligible'] for stage in read(identity.work()/'conclusion.json')['panels'].values() for v in stage['by_salt'].values())
    cases={};panel=[]
    for stage,keys in GROUPS.items():
        for f in FRAMES[stage]:
            for k in keys:
                for n in ('0',REF[k][3]):
                    cell=dict(salt=k,count=n,frame=f,stage=stage)
                    for arm in 'ADBC':
                        count=n if arm in 'AC' else 'unspecified';base=known[f'{k}/name/{f}/{count}'];name=REF[k][1] if arm in 'AD' else fullname(k,n)
                        prefix='Salt identifier: '+name+'.\nWater molecules per salt formula unit: '
                        prompt=prefix+count+'\n'+QUESTIONS[f]
                        chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                        enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True);p=chat.index(prompt)
                        def at(pos):return next(i for i,(l,r) in enumerate(enc.offset_mapping) if l<=pos<r)
                        sites=[at(p+len('Salt identifier: ')+len(name)-1),at(p+len(prefix)+len(count)-1),at(chat.index('?',p+len(prefix))),len(enc.input_ids)-1]
                        assert sites==sorted(sites) and len(enc.input_ids)+20<=128
                        matches=old.get(tuple(enc.input_ids),[])
                        if arm in 'AD':
                            assert prompt==base['prompt'] and chat==base['actual_input'] and sites==base['sites'] and (base_run,base) in matches
                            key=base['case_id'];source=base_run
                        else:
                            assert not matches, 'Exact archived input exists. Reuse before registration.'
                            key=f'{k}/{arm}/{f}/{n}';source=None
                            assert prompt==base['prompt'].replace('Salt identifier: '+base['value']+'.','Salt identifier: '+name+'.',1)
                        q=base|dict(case_id=key,arm=arm,mode='name',count='unspecified' if arm=='D' else n,number_field=count,value=name,prompt=prompt,actual_input=chat,input_ids=enc.input_ids,sites=sites,source_run=source)
                        if key in cases:assert cases[key]==q
                        cases[key]=q;cell[arm]=key
                    panel.append(cell)
    qs=list(cases.values());new=[q for q in qs if q['source_run'] is None]
    assert len(qs)==len({tuple(q['input_ids']) for q in qs})==56 and len(new)==32 and len(panel)==16
    write_lines(OUT/'questions.jsonl',qs);save(OUT/'material.json',dict(sources=REF,rules=RULE,panel=panel,base_run=base_run,
        number_control={f'{f}/{n}':f'anonymous/anon/{f}/{n}' for k,rec in REF.items() for f in FRAMES[next(s for s in GROUPS if k in GROUPS[s])] for n in ('0',rec[3])}))
    p=read(original/'protocol.json');deps=dict(p['analysis']['selection']['deps'])
    for name in ('powder_name_score.py','hydration_colour.py','hydration_score.py','hydrate_identity.py'):
        v=ENTRY.with_name(name);deps[v.relative_to(ROOT).as_posix()]=file_sha(v)
    sha=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY);sel=dict(deps=deps,hashes={n:file_sha(OUT/n) for n in ('history.json','material.json')},rules=RULE)
    p=p|dict(title=TITLE,objective=WHY,principle=RULE['design'],hypothesis=RULE['prediction'],alternatives=RULE['limits'],criteria=RULE['gate'],entrypoint_sha256=code,family_ids=['real-object-color','crystal-identity','full-name-colour-retrieval'],
        dataset=p['dataset']|dict(id=METHOD,revision=sha,questions_file_sha256=sha,content_sha256=sha,case_count=len(qs),exposure=RULE['split'],split_manifest_sha256=digest(panel)),
        acquisition=p['acquisition']|dict(seed=3220,code_sha256=digest(deps),environment_sha256=digest(powder.parent.runtime_identity()),entrypoint_sha256=code,questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in new])),
        analysis=p['analysis']|dict(method_version=METHOD,selection=sel,scoring_sha256=digest([RULE,deps[ENTRY.with_name('hydration_score.py').relative_to(ROOT).as_posix()]]),code_sha256=digest(deps)))
    powder.parent.validate_plan(p);save(OUT/'protocol.json',p);print('Frozen: 24 parent inputs, 32 new, 16 matched cells.',flush=True)

def execute():
    import unaided_crop_native as native
    from powder_name_score import verify_and_score
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True);rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for src in [rc/n for n in ('protocol.json','questions.jsonl','preflight.json')]+[OUT/n for n in ('material.json','history.json','registration.json')]:shutil.copyfile(src,w/src.name)
    p=read(w/'protocol.json');qs=lines(w/'questions.jsonl');sel=p['analysis']['selection']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(w/'questions.jsonl')==p['dataset']['content_sha256'] and digest(p)==read(w/'preflight.json')['plan_sha256']
    assert read(rc/'review.json')['server_run_id']==read(w/'registration.json')['id'] and all(file_sha(ROOT/n)==h for n,h in sel['deps'].items()) and all(file_sha(w/n)==h for n,h in sel['hashes'].items())
    d=w/'new';d.mkdir(exist_ok=True);fresh=[q for q in qs if not q['source_run']];assert digest([q['input_ids'] for q in fresh])==p['acquisition']['inputs_sha256']
    write_lines(d/'questions.jsonl',fresh)
    print('Starting 32 new native colour responses. 24 archived inputs skipped.',flush=True)
    with patch.object(native,'PARTS',SITES):native.collect(d,p)
    verify_and_score(w,d,qs,p)
if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':execute()
