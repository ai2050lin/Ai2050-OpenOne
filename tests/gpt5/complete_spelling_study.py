"""Register complete lexical sequence scores on the already exposed noun families."""
from pathlib import Path
import shutil
import sys
from complete_spelling_history import D, SPELL, REQUEST, ROOT, Client, read, save, file_sha, checked_dir, TITLE, WHY, METHOD
from unaided_colour_memory import lines, write_lines, MODEL, digest, validate_plan
from deploy.test_archive_client import runtime_identity

ENTRY=Path(__file__).resolve()
DEPS=['tests/gpt5/complete_spelling_run.py','tests/gpt5/complete_spelling_score.py','tests/gpt5/complete_spelling_history.py',
      'tests/gpt5/fine_request_score.py','tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py']
RULE=dict(population='All 104 reference, 104 direct colour and 104 direct shape prefixes in the qualifying parent frame. Existing 53 discovery/51 held split, eligible 47 held donors frozen; same human colour, different family. All longer/pilot data remain retrievable with old failure reasons. No new family or transfer across both frames. Use no unexposed lockbox.',
    readout='For all 14 unspaced lower and title forms, sum unrounded float64 log-softmax for each token at prefix and after the exact first piece. No EOS factor or division by token length. Retain actual IDs, chosen logits, log partitions, full vocabulary hashes, response spelling and EOS separately. Two-token controls use first-only and a cyclic wrong continuation with different token at equal length on same context; shared full-vocabulary normalization. Compute train-only per-form and per-arm background removal as in 3261. Primary means I_shape and I_color-I_shape in each crossed direction; I is own cosine minus fixed same-hue wrong donor cosine. Same-case controls. Bootstrap 30000 paired families, joint Bonferroni 8 CI, individual mean >=.05, lower>0 and both identity and word permutation p<=.00625 in 3999 draws as in 3261. Seed 3262. Require all 14 words, >=24 held families in >=3 hues, original behaviour gate. Report complete vs first/wrong paired changes descriptively with the same CI. No superiority or equivalence claimed without separate preregistration.',
    calibration='Check original token IDs and append tokenization on every eligible real prefix. Verify all 312 first-step full BF16 hashes using previous saved full vocabularies or archived B39 state via same 8-row native projection. Discovery-only engineering sentinel: 8 deterministic fit records including reference and requests, compute 5 candidate continuations as 5 separately masked branches at identical positions; compare each B39 state and complete vocabulary bitwise against conventional separate 8x80 continuations. Only use packed execution if all match and its prefix matches archive on all 8. If unequal use conventional original layout, retaining failed comparison. All measured natural first-piece continuations must agree with archived second-token top ID. On failure stop scientific scoring and archive. Original first-time scores never replaced by packed prefix values.',
    controls='Both wrong ending and first-only contrast only modify five uppercase spellings. Record same-form lower/lower and title/title as well as crossed. Comparisons across endpoints are paired; lexical association, polysemy and stable tokenization remain alternatives.',
    budget='Single local GPU BF16 original 40 layers. 312 prefixes x5, 40 sentinel serial branch states; approx 3–35 minutes. Peak disk reservation 4 GiB. Preserve selected values and lossless B39 branch states from which the complete conditional vocabularies can be regenerated. No prompt answers requested or added. Second piece is a conditional likelihood probe, never classified as model-generated unless actual output matches.')

def register(token):
    if (D/'registration.json').exists(): print(read(D/'registration.json')['id']);return
    from transformers import AutoTokenizer
    checked_dir(D,4*2**30,operation=TITLE)
    h=read(D/'history.json');assert h['queries'][0]['total']==0
    old=read(SPELL/'spelling.json');words=old['words']
    seq={f:[old['mapping'][w][f]['sequences'][0]['ids'] for w in words] for f in ('lower','title')}
    complex_words=[i for i,v in enumerate(seq['title']) if len(v)==2]
    starts=[seq['title'][i][0] for i in complex_words]
    endings=[seq['title'][i][1] for i in complex_words]
    wrong=[next(v for v in endings[j+1:]+endings[:j] if v!=t) for j,t in enumerate(endings)]
    assert len(set(starts))==len(complex_words)==5 and len(words)==14
    tk=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    rows=lines(SPELL/'case_results.jsonl')
    qs=[{k:r[k] for k in ('case_id','id','noun','family_id','stage','panel','frame','attribute','prompt','actual_input','input_ids','expected')} for r in rows if r['panel'] in ('reference','request') and r['values']]
    assert len(qs)==len({tuple(q['input_ids']) for q in qs})==312
    for q in qs:
        for f,values in seq.items():
            for w,ids in zip(words,values):
                surface=old['mapping'][w][f]['text']
                assert tk.encode(q['actual_input']+surface,add_special_tokens=False)==q['input_ids']+ids
    sent=[]
    for panel,attr,n in [('reference','color',3),('request','color',3),('request','shape',2)]:
        pool=sorted(q['case_id'] for q in qs if q['stage']=='fit' and (q['panel'],q['attribute'])==(panel,attr))
        sent+=pool[:n]
    spec=dict(words=words,sequences=seq,indices=complex_words,starts=starts,endings=endings,wrong=wrong,sentinels=sent)
    save(D/'material.json',spec);write_lines(D/'questions.jsonl',qs)
    base=read(REQUEST/'protocol.json');code=file_sha(ENTRY);deps={n:file_sha(ROOT/n) for n in DEPS};sha=file_sha(D/'questions.jsonl')
    p=base|dict(title=TITLE,objective=WHY,principle=RULE['readout'],hypothesis='完整词语在两个拼写方向均保留问形状的同物优势，问色进一步加强该优势。',alternatives=RULE['controls'],criteria=RULE['calibration']+' '+RULE['readout'],entrypoint_sha256=code,execution_args=['run'],
        dataset=base['dataset']|dict(id=METHOD,revision='1',case_count=len(qs),questions_file_sha256=sha,content_sha256=sha,split_manifest_sha256=file_sha(REQUEST/'matches.json'),exposure=RULE['population']),
        acquisition=base['acquisition']|dict(questions_file_sha256=sha,inputs_sha256=digest([[q['input_ids'],starts] for q in qs]),code_sha256=digest(deps),entrypoint_sha256=code,environment_sha256=digest(runtime_identity()),generation=dict(script_args=['run'],width=80,batch=8,forced_first_ids=starts,max_new_tokens=1,greedy=False),capture=dict(layers=[39],readouts=['after actual prefix','after each forced first piece'],boundary=RULE['readout'])),
        analysis=dict(method_version=METHOD,selection=dict(rules=RULE,material=file_sha(D/'material.json'),history=file_sha(D/'history.json'),dependencies=deps),code_sha256=digest([deps,code]),scoring_sha256=deps['tests/gpt5/complete_spelling_score.py'],required_artifact_roles=['questions','results','case_results','native_field']))
    validate_plan(p);save(D/'protocol.json',p);c=Client(token_file=token);pf=c.preflight(p);save(D/'preflight.json',pf)
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    reg=c.start(pf,'complete-forms-'+digest(p)[:18],'new_acquisition',WHY,h['parents'][SPELL.name]['run'])
    save(D/'registration.json',reg);shutil.copyfile(ENTRY,D/'test.py');print(reg['id'],len(qs),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':register(sys.argv[2])
    elif sys.argv[1]=='run':
        p=read(D/'protocol.json');s=p['analysis']['selection']
        assert digest(p)==read(D/'preflight.json')['plan_sha256'] and p['entrypoint_sha256']==file_sha(ENTRY)
        assert read(D/'registration.json')['state']=='running' and file_sha(D/'questions.jsonl')==p['dataset']['content_sha256']
        assert s['material']==file_sha(D/'material.json') and s['history']==file_sha(D/'history.json')
        assert all(file_sha(ROOT/k)==v for k,v in s['dependencies'].items())
        from complete_spelling_run import collect
        from complete_spelling_score import score
        collect();score()
