"""Freeze the target and native B20 site before opening any held request deltas."""
from pathlib import Path
import shutil
import sys
from request_delta_history import D,EARLY,TARGET,NATIVE,REQUEST,ROOT,Client,read,save,file_sha,checked_dir,METHOD,TITLE,WHY
from unaided_colour_memory import digest,validate_plan,lines

ENTRY=Path(__file__).resolve()
DEPS=['request_delta_history.py','request_delta_inputs.py','request_delta_predict.py','request_delta_score.py','early_fine_predict.py']
RULE=dict(unit='One original object family with paired colour/shape questions. 53 fit, original 47 eligible held, 4 lacking original controls; no new identities or lockbox. Only original direct behavior-qualified frame. Archive both old frames including missing indicators. Condition 1 and 0 differ only in the single request token, and same final token at same index later. Require early B20 before name and at name end exactly identical between arms and final positions verified for all 104 direct families. No new model run. Verify input, snapshots, source hashes and 14 word scores.',
    endpoint='At held final prompt token use original B20 post-MLP clean residual vectors; primary X=colour minus shape in FP64 decoded from BF16, single fixed position and layer. Target each arm: per-word logsumexp of the two actual unspaced complete word sequence log probabilities (lower/title). Center 14 coordinates and divide by row norm within each arm, subtract shape profile from colour profile. Decompose target into train-only common 14-vector and subject-specific residual. Report both, actual unnormalized shifts in log-scores and mean across words separately. Correct target is kept away until predictions seal. Separately lower, title and title-first-only descriptive. No answer, held human hue, B39, generated token, alternate question output, or real later logits as model input.',
    methods='Representations use fit mean, unit rows, linear Gram and an intercept, ridge alpha=1 and same training families. Baselines common mean, spelling trigrams, last embedding, averaged embedding, coarse noun category, name length/position, five-block combined static, early noun B20, either single-arm B20 final, equal-kernel combination of both final arm states with static budget matched. Main equal kernel of static combined and paired delta; paired-delta alone diagnostic. Compare matched method with its own static component and a different held object delta component, cyclic shifts within (coarse noun category, exact final position and token), never using held targets. Skip singleton strata for mismatch comparison only, require at least 24 strict peer families and three strata; report unavailable reasons/coverage.',
    gate='At least 24 eligible original held families. Primary reduction in family-averaged MSE (mean on 14 coordinates) at least 2 percent and simultaneous two-sided family bootstrap lower bound >0 versus every baseline including strict mismatch in its own eligible subset; 30000 shared bootstrap replicates per population, Bonferroni for number of planned contrasts. Both one-sided randomization tests p<=.025 (3999 draws): reassign delta contribution within same final position/token and within same category+position/token respectively, keeping static contribution and family unit fixed. Require both tests to have >1 possible assignment. Report individual signs, mean request offset/zero predictor and remaining error. No significance inference on post-hoc bins. Existing frame and identity gates remain. If any gate fails stop before native intervention. 47 pairs gives approximate nominal 80% power around 0.41 paired SD before correction.',
    budget='CPU analysis of existing Qwen3-14B original BF16 fields and complete word scores. Budget 1 GiB disk, no CUDA or model generation.')
def freeze(token):
    if (D/'registration.json').is_file():print(read(D/'registration.json')['id']);return
    checked_dir(D,2**30,operation=TITLE)
    h=read(D/'history.json');assert h['queries'][0]['total']==0
    material=read(EARLY/'material.json')
    native={r['case_id']:r for r in lines(NATIVE/'questions.jsonl')}
    for t in material['table'].values():
        a,b=(native[t['cases'][n]] for n in ('color','shape'))
        seq=a['input_ids'];alt=b['input_ids'];last=t['site'][-1]
        assert a['sites']==b['sites']==t['site'] and a['changed_position']==b['changed_position']==t['changed']
        assert t['span'][-1]<t['changed']<last==len(seq)-1 and last==len(alt)-1
        assert [j for j,(x,y) in enumerate(zip(seq,alt,strict=True)) if x!=y]==[t['changed']] and seq[last]==alt[last]
        t['end_token']=seq[last];t['request_tokens']=[seq[t['changed']],alt[t['changed']]]
    assert len(material['table'])==104 and sum(t['fit'] for t in material['table'].values())==53
    assert read(REQUEST/'material.json')['request']['frames']['0']['individually_passed']
    save(D/'material.json',dict(table=material['table'],words=material['words'],site='B20 output, same last token, before generation'))
    code=file_sha(ENTRY);deps={k:file_sha(ENTRY.with_name(k)) for k in DEPS};base=read(TARGET/'protocol.json')
    p=base|dict(title=TITLE,objective=WHY,hypothesis='答前 B20 对请求的物名特异变化，能在预留家族的完整细色词差上超过单臂、静态和同类同位错配。',alternatives=RULE['methods'],principle=RULE['endpoint'],criteria=RULE['gate'],entrypoint_sha256=code,execution_args=['run'],analysis=dict(method_version=METHOD,selection=dict(rules=RULE,dependencies=deps,materials=file_sha(D/'material.json'),history=file_sha(D/'history.json')),code_sha256=digest([code,deps]),scoring_sha256=deps['request_delta_score.py'],required_artifact_roles=['questions','results','case_results','native_field']))
    validate_plan(p);save(D/'protocol.json',p);shutil.copyfile(TARGET/'questions.jsonl',D/'questions.jsonl')
    c=Client(token_file=token);pf=c.preflight(p);save(D/'preflight.json',pf);parent=h['parents'][TARGET.name]['run']
    assert any(v['run_id']==parent and 'same_acquisition_key' in v['reasons'] for v in pf['matches']) and not any('same_analysis_key' in v['reasons'] for v in pf['matches'])
    reg=c.start(pf,'request-delta-'+digest(p)[:18],'analysis_only',WHY,parent);save(D/'registration.json',reg);shutil.copyfile(ENTRY,D/'test.py');print(reg['id'],flush=True)
def run():
    p=read(D/'protocol.json');s=p['analysis']['selection']
    assert p['entrypoint_sha256']==file_sha(ENTRY) and digest(p)==read(D/'preflight.json')['plan_sha256'] and read(D/'registration.json')['state']=='running'
    assert all(file_sha(ENTRY.with_name(k))==v for k,v in s['dependencies'].items()) and all(file_sha(D/n)==s[k] for n,k in [('material.json','materials'),('history.json','history')])
    from request_delta_inputs import extract
    from request_delta_predict import predict
    from request_delta_score import score
    extract();predict();score()
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='run':
        from contextlib import redirect_stdout
        with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):run()
