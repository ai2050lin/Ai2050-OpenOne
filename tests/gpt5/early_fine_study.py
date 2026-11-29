"""Freeze the early residual, nuisance treatment, comparison models and family gates."""
from pathlib import Path
import shutil
import sys
from early_fine_history import D,TARGET,NATIVE,REQUEST,ROOT,METHOD,TITLE,WHY,Client,read,save,file_sha,checked_dir
from unaided_colour_memory import lines,digest,validate_plan

ENTRY=Path(__file__).resolve()
DEPS=['early_fine_extract.py','early_fine_predict.py','early_fine_score.py','early_fine_history.py']
RULE=dict(population='Reuse 3262 complete sequence targets and 3295 direct question early fields. One subject per identity/family, fixed 53 original fit families, 47 eligible old held from matches; four ineligible not used. Two balanced requests, same prompt through object and following period, keep exact future difference index. All 416 old 3295 records kept incl long-frame failures. Primary claim requires >=24 eligible held, >=3 human hue groups and original frame behavior. Exposure inherited. No new forwards.',
    site='Only scientific source B20 post-MLP residual at last noun token. Same prefix up to request; verify paired token IDs, zero-based sites/span and changed token. Require bit identity for B20 at pre-name and end-name, embedding and mean span in every pair. Stop on mismatch, before interpreting output. No layer selection, no change of site after evaluation. B20 pre-name negative control. No eval hue, future scores or alternate response as predictive input. Two scoring functions know which request the researcher is evaluating; both use identical information from before the request.',
    endpoint='Main: within-prompt 14 complete word log probabilities pooled by logaddexp of lower/title surface sequence. Remove common level and scale via centered unit norm. For each arm, use 53 fit cases only to regress this vector on known reference hue one-hot and centered-unit 11 actual basic hue scores by ridge alpha 1 with unpenalized intercept. Evaluate vector residual including held cases with same frozen coefficients; hue and basic output are used only to define target, never prediction. Separate lower, title, and title-first-piece diagnostic targets; whole-word scores are sequence prefix probabilities. No EOS likelihood. No substitution of different format, pooled targets or prior old answer as an input feature.',
    estimators='Same train families/14 output dimensions for every method. Per-feature block train mean, row unit norm and linear Gram; FP64 ridge penalty 1 and unpenalized target mean. Baselines global mean, WordNet coarse category, boundary padded character trigram counts (fit vocabulary), length (name tokens, characters, end-name position), static mean and last-token embeddings, equal-kernel mean of these 5 blocks. Native B20 alone; main equal weighting of baseline combined kernel and early B20. Controls combine same base with pre-name B20 or static-last instead of contextual state. Keep all, no choosing best after holdout.',
    gate='Require >=2% mean squared error improvement over each baseline (excluding diagnostic early-only), on both request arms, paired family bootstrap 30000 draws, lower bound above zero simultaneous Bonferroni 95% intervals over 9 baselines x 2 arms. MSE is mean square over 14 word coordinates, family equal. Independently permute the held B20 kernel rows within external basic hue, holding other kernel blocks fixed; 3999 equally seeded paired shuffles, one-sided p<=.025 on each main arm. All conditions conjunctive. Also report per-family signed residuals, predictions, point errors, held advantage and counterexamples. Other spellings descriptive. Power at 47 paired families approx 0.4 paired SD before multiplicity. No assertion of new-identity replication, pathway participation or parameter storage.',
    budget='CPU float64 on archived BF16, no new model run. Disk peak reservation 1 GiB; forecast data sealed before loading held scores for evaluation.')
def freeze(token):
    if (D/'registration.json').is_file():print(read(D/'registration.json')['id']);return
    checked_dir(D,2**30,operation=TITLE)
    h=read(D/'history.json');assert h['queries'][0]['total']==0
    prev=read(TARGET/'protocol.json');q=lines(TARGET/'questions.jsonl');native={r['case_id']:r for r in lines(NATIVE/'questions.jsonl')}
    req=[r for r in q if r['panel']=='request'];keys=sorted({r['id'] for r in req});matches=read(REQUEST/'matches.json');table={}
    for k in keys:
        both={r['attribute']:r for r in req if r['id']==k}
        a,b=[native[both[x]['case_id']] for x in ('color','shape')]
        assert a['sites']==b['sites'] and a['span']==b['span'] and a['span'][-1]==a['sites'][1]
        assert a['sites'][0]<a['span'][0] and a['sites'][1]<a['changed_position'] and len(a['input_ids'])==len(b['input_ids'])
        assert [i for i,(u,v) in enumerate(zip(a['input_ids'],b['input_ids'])) if u!=v]==[a['changed_position']]
        assert all(native[r['case_id']]['input_ids']==r['input_ids'] for r in both.values())
        table[k]=dict(noun=a['noun'],category=a['category'],family=both['color']['family_id'],fit=both['color']['stage']=='fit',
            held=matches[k]['eligible'],exclusion=matches[k]['reasons'],span=a['span'],site=a['sites'],changed=a['changed_position'],
            cases={x:r['case_id'] for x,r in both.items()})
        assert both['color']['family_id']==both['shape']['family_id'] and both['color']['stage']==both['shape']['stage']
    assert len({a['family'] for a in table.values()})==len(table)==104
    assert sum(a['fit'] for a in table.values())==53 and sum(a['held'] for a in table.values())==47
    assert read(REQUEST/'material.json')['request']['frames']['0']['individually_passed']
    save(D/'material.json',dict(table=table,words=read(TARGET/'material.json')['words'],source='B20 post-MLP at the last subject token'))
    versions={n:file_sha(ENTRY.with_name(n)) for n in DEPS};code=file_sha(ENTRY)
    sel=dict(rules=RULE,dependencies=versions,material=file_sha(D/'material.json'),history=file_sha(D/'history.json'))
    p=prev|dict(title=TITLE,objective=WHY,principle=RULE['endpoint'],criteria=RULE['gate'],alternatives=RULE['estimators'],
        hypothesis='在共同物名位置的上下文状态可在新指标的原家族留出上预测后续细色词分数，并超过相同训练预算的拼写和静态特征。',
        entrypoint_sha256=code,execution_args=['run'],analysis=dict(method_version=METHOD,selection=sel,code_sha256=digest([code,versions]),scoring_sha256=versions['early_fine_score.py'],required_artifact_roles=['questions','results','case_results','native_field']))
    validate_plan(p);save(D/'protocol.json',p);shutil.copyfile(TARGET/'questions.jsonl',D/'questions.jsonl')
    c=Client(token_file=token);pf=c.preflight(p);save(D/'preflight.json',pf);parent=h['parents'][TARGET.name]['run']
    assert any(x['run_id']==parent and 'same_acquisition_key' in x['reasons'] for x in pf['matches'])
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    r=c.start(pf,'early-fine-'+digest(p)[:18],'analysis_only',WHY,parent);save(D/'registration.json',r);shutil.copyfile(ENTRY,D/'test.py');print(r['id'],flush=True)
def run():
    p=read(D/'protocol.json');s=p['analysis']['selection']
    assert digest(p)==read(D/'preflight.json')['plan_sha256'] and p['entrypoint_sha256']==file_sha(ENTRY) and read(D/'registration.json')['state']=='running'
    assert file_sha(D/'history.json')==s['history'] and file_sha(D/'material.json')==s['material']
    assert all(file_sha(ENTRY.with_name(n))==v for n,v in s['dependencies'].items())
    from early_fine_extract import extract
    from early_fine_predict import forecast
    from early_fine_score import evaluate
    extract();forecast();evaluate()
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='run':
        from contextlib import redirect_stdout
        with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):run()
