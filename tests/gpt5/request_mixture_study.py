"""Register a single out-of-family probability interpolation before fitting its weight."""
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from full_request_mixture_material import D, METHOD, TITLE, TRAIN, TRANSFER, Client, checked_dir, read, save, file_sha
from unaided_colour_memory import digest, validate_plan

ENTRY=Path(__file__).resolve()
WHY='冻结一个只用53个发现家族逐家族留一拟合的全局概率混合比例，评价相同42个已曝光物名中是否能同时改进原物偏移、共同问色和等比例错名三个预测，定位概率过度集中的代价。'
DEPS=('full_request_mixture_material.py','request_mixture_score.py','full_request_shift_score.py','lexicon_specificity_material.py')
RULE=dict(population='Reuse all 53 calibration families and 21 disjoint old evaluation pairs/42 families (44 nouns including 2 training sentinel nouns and 88 questions). All 42 original outcomes exposed before this analysis proposed, none fitted. No new inference. Same released input identities, original behaviour and full-vocabulary native sentinel verification; no edits to parsing or exclusions. The 24 independent near-class external identity pairs remain a separate gate.',
    fitting='53 equal-weight leave-one-family-out folds. Each trained on the other 52. The common distribution C is their arithmetic mean of full softmax colour distributions. Individual distribution S_i=softmax(word logits of i + average centered colour-minus-word logits from those 52). Choose ONE lambda in [0,1] minimizing equal-family mean KL(actual colour || (1-lambda) C + lambda S_i), 151936 tokens. Convex 1D problem; choose lambda=0 if derivative at 0 is nonnegative (includes all ties), lambda=1 if derivative at 1<=0, otherwise solve monotone derivative root. Use float64, fixed absolute root tolerance 1e-12. No extra feature, intercept, per-item coefficient or refit on evaluation.',
    forecast='Seal weight, inputs, timestamp and per-family SHA for 42 full-vocabulary probability forecasts before reading held colour targets for scoring. Reuse archived parent per-family full-vocab shifted forecasts and global train distribution from all 53. Compare lambda=0, lambda=1, and same lambda on the frozen category/position-matched wrong noun, leaving the common distribution unchanged. Historical prospective parent and present post-hoc evaluation distinguished.',
    primary='All three pairwise mean KL improvements >=0.10 nat, every 95% familywise Bonferroni two-sided 30000 paired-bootstrap interval lower bound >0. Average the two family gains per pair, seed3269, resample independent pairs, not tokens. Reproduce original behaviours, three endpoint/wrong-shift KLs and first predictions. Gates conjunctive. Absolute descriptive replacement: also mean KL 95% bootstrap upper<=0.50 nat and top1>=75% (same as parent). No tuning after failure.',
    secondary='Keep observed next token, calibrated top and ties, correct token rank, full natural answers and EOS, training-only fit loss, maximum incorrect probabilities and loss/gain for each noun and pair. Severe overconfident shift = shift top differs from actual top, predicted top probability >=0.5 while actual probability of that token <=0.01. Check reduction at that same token, recovered/lost top1 vs each endpoint. Hard-error subsets descriptive and are never gates. Real human hues only for separate comparison with natural answers.',
    resources='CPU only, <=2 GiB new on D, no new GPU/native generation. Past raw data and code addressed by sealed hashes. Public forecast seal remains open to replication; no fresh blind claims.')
def freeze(token):
    if (D/'registration.json').exists():return print(read(D/'registration.json')['id'])
    checked_dir(D,2*2**30,operation=TITLE)
    pr=read(D/'material-preview.json');history=read(D/'history.json');assert pr['history']==file_sha(D/'history.json') and (pr['train'],pr['held'],pr['pairs'])==(53,42,21)
    c=Client(token_file=token)
    same=c.request('/runs?'+urlencode(dict(method=METHOD,limit=100)));assert not same['total'],'同方法已有记录，先复用'
    parent={}
    for folder in (TRAIN,TRANSFER):
        p=history['parents'][folder.name];rec=c.request('/runs/'+p['run']+'/receipt?verify=true')
        assert rec['receipt_sha256']==p['receipt'] and rec['readback_verified'] and not rec['missing_core_roles']
        hs={a['name']:a['sha256'] for a in rec['artifacts']};names=set(p['files'])
        if folder==TRAIN:names.update(read(TRAIN/'vocab.json')['files'])
        else:
            names.update(('fit.npz','forecast.npz','scores.json','case_results.jsonl','validation.json','物品原值-3D.html','view-check.json','word/vocab.json','color/vocab.json','word/calibration.json','color/calibration.json'))
            for arm in ('word','color'):names.update(arm+'/'+n for n in read(TRANSFER/arm/'vocab.json')['files'])
        assert all(file_sha(folder/n)==hs[n] for n in names)
        parent[folder.name]=dict(id=p['run'],receipt=p['receipt'],files={n:hs[n] for n in sorted(names)})
    save(D/'source.json',dict(runs=parent,exact=same))
    shutil.copyfile(TRANSFER/'questions.jsonl',D/'questions.jsonl')
    save(D/'seal.json',dict(history=file_sha(D/'history.json'),material=file_sha(D/'material-preview.json'),source=file_sha(D/'source.json'),rules=RULE))
    eh=file_sha(ENTRY);deps={n:file_sha(ENTRY.with_name(n)) for n in DEPS}
    orig=read(TRANSFER/'protocol.json');plan=orig|dict(title=TITLE,objective=WHY,principle=RULE['fitting'],
        hypothesis='只用发现侧校准的概率混合在历史复核物名上同时打败两个端点和同类错名。',alternatives='共同问色先验、对象联想、概率收缩、词形/格式、测量曝光和模板特异性。',
        criteria=RULE['primary'],entrypoint_sha256=eh,execution_args=['run'],
        analysis=dict(method_version=METHOD,code_sha256=digest([eh,deps]),scoring_sha256=deps['request_mixture_score.py'],
                      selection=dict(rules=RULE,dependencies=deps,seal=file_sha(D/'seal.json')),required_artifact_roles=['case_results','questions','results','native_field']))
    validate_plan(plan);save(D/'protocol.json',plan);pf=c.preflight(plan);save(D/'preflight.json',pf)
    assert any(r['run_id']==pr['parent_run'] and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
    assert not any('same_analysis_key' in r['reasons'] for r in pf['matches'])
    record=c.start(pf,'request-mix-'+digest(plan)[:18],'analysis_only',WHY,pr['parent_run'])
    save(D/'registration.json',record);shutil.copyfile(ENTRY,D/'test.py');print(record['id'],flush=True)

def run():
    from request_mixture_score import fit, forecast, score
    p=read(D/'protocol.json');s=p['analysis']['selection']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and digest(p)==read(D/'preflight.json')['plan_sha256'] and read(D/'registration.json')['state']=='running'
    assert file_sha(D/'seal.json')==s['seal'] and all(file_sha(ENTRY.with_name(n))==h for n,h in s['dependencies'].items())
    seal=read(D/'seal.json');assert all(file_sha(D/name)==seal[key] for key,name in [('material','material-preview.json'),('source','source.json'),('history','history.json')])
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('CPU evaluation: fitting only on released discovery families.',flush=True)
        fit();forecast();score()

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='run':run()
