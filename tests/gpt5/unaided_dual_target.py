"""Register symmetric readouts for human typical colour and the model's actual answer."""
from pathlib import Path
from urllib.parse import urlencode
import shutil
import sys
from unaided_language_transfer import (PARENT as TRAIN, OUT as PREVIOUS, ROOT, Client, checked_dir, digest, file_sha,
    read,save,lines,validate_plan,write_lines)

TEST=TRAIN.parent/'run-5_anqrqw'
OUT=PREVIOUS.parent/'unaided_dual_target_v1'
ENTRY=Path(__file__).resolve()
SCORE=ENTRY.with_name('unaided_dual_target_score.py')
METHOD='unaided-typical-vs-actual-cross-run-symmetric.v1'
WHY='复用不重叠家族的两轮真实原场，在同样输入、样本和预算下分别预测人类典型色与模型实际作答，检验答前信号是否超越简单先验地区分两个目标。'
RULES=dict(
    exposure='Fit only on 3201 discovery families. Test only on every one of 3200 discovery cases; family and exact nouns disjoint. Prior answer summaries and examples public to investigator. Cross-run discovery replication, no virgin test families, GPU or intervention. Model, tokenizer, precision, capture sites and greedy policy must match. English question templates must match after substituting noun and answer-language slots. Reject mismatched acquisitions.',
    fit='Keep English questions common to both runs. For each held test frame fit on the other frame, and evaluate same vs opposite requested answer language. Restrict training families to those whose English and Chinese outputs BOTH finish and parse as requested-language single basic hue in that training frame; selection independent of correctness. One row per included family per fit and identical row sets for human vs actual targets and the two language-transfer arms. Two 11-class one-hot target matrices; consecutive fits share feature centering, row L2 normalization, intercept and dual ridge penalty 1. Mark missing target classes. Predict every held row before joining its actual answer. No test labels used in fitting or choice of position.',
    independent_unit='For each target agreement endpoint, report all rows, evaluable rows and family-weighted estimates. Primary concerns only rows in which two known targets disagree. Average within test family before comparing families. No unseen or invalid answer imputed. Report missing, fine, mixed and truncated answers separately. Human target can be scored on all held rows. Cross-language same-noun comparator uses actual answer from other output-language arm, diagnostic, not an input or forward prediction.',
    primary='One site and arm: B39 after on last prompt token, same requested answer language, opposite wording. For a disagreement h vs a, compute U=sHuman[h]-sHuman[a], V=sActual[a]-sActual[h]; S=(U+V)/2. For each family compare S to the best family mean S among four symmetry-matched baselines (training priors, training category priors, static embedding at last noun token, mean static embedding across noun span). Gain G=S-max(baselines). Primary claim requires mean U>0, mean V>0, mean G>=0.02 and exact one-sided sign test on nonzero G vs 1/2 p<=.05. Zero tolerance 1e-10; families without discordant rows excluded only from primary. Exact binomial sign-test design sensitivity for >=80% power at sign probability .8 (alpha=.05); minimum sample is smallest n reaching that power. Also require observed design power>=.80 at realized nonzero n since exact power is nonmonotonic. If insufficient, retain all descriptive estimates, scores, counts and 95% family percentile bootstrap intervals (10000, seed 3204) but no claim or causal continuation, whatever nominal p. One primary comparison, other sites/language controls descriptive.',
    other='B39 at noun end / named colour cue / answer-language token, B20 pre/write/post at four positions, same/cross language fits, per-language complete confusion and term distribution, actual/human cross-target outcomes, hard selections and errors saved. No inference of storage or latent colour from late trained scores. Native bits before answer-language cue and independent SVD vs dual solve must agree. No held-target comparisons used to select examples for fitting. Minimum check of 12 valid bilingual training families per frame; otherwise archive material/calibration failure.',
    materials='Prepare English-language, answer-blind local questionnaire forms for food powders and scoped human reference acquisition. Counterbalance aliases across forms, same sense, same referent per respondent only once; separate colour and uncertainty, allow free text or no characteristic colour. Do not send or count responses. Keep exposure and scope pending where unresolved.')

def history(token):
    checked_dir(OUT,200*2**20,operation='跨运行对称目标预测')
    c=Client(token_file=token);qs=[]
    for k,v in [('method',METHOD),('q','对称预测'),('q','实际答色'),('q','跨作答语言'),('q','无档案')]:
        d=c.request('/runs?'+urlencode({k:v,'limit':35}))
        qs.append(dict(term=v,total=d['total'],rows=[[x['id'],x['plan']['title']] for x in d['items']]))
    parents={}
    for folder in (TRAIN,TEST,PREVIOUS):
        r=read(folder/'closeout.json');a=c.request('/runs/'+r['run']+'/receipt?verify=true')
        assert a['readback_verified'] and not a['missing_core_roles'] and a['receipt_sha256']==r['receipt']
        names=['conclusion.json','protocol.json']
        if folder==PREVIOUS:names+=['material.json']
        else:names+=['questions.jsonl','case_results.jsonl','native.json','native-answers.jsonl',*read(folder/'native.json')['files']]
        if folder==TEST:names+=['物品原值-3D.html','view-check.json','alias-pairs.json']
        hashes={x['name']:x['sha256'] for x in a['artifacts']}
        assert all(file_sha(folder/n)==hashes[n] for n in names)
        parents[r['run']]=dict(receipt=r['receipt'],files={n:hashes[n] for n in names})
    save(OUT/'history.json',dict(queries=qs,parents=parents,train=read(TRAIN/'closeout.json')['run'],test=read(TEST/'closeout.json')['run'],why=WHY))
    print([(x['term'],x['total']) for x in qs])

def freeze(token):
    h=read(OUT/'history.json');assert h['queries'][0]['total']==0
    train=read(TRAIN/'protocol.json');test=read(TEST/'protocol.json')
    for k in ('tokenizer_sha256','model_snapshot','model_id','capture','precision','generation'):
        assert train['acquisition'][k]==test['acquisition'][k],k
    for k in ('weights','fields','eos','positions','exact'):
        assert read(TRAIN/'native.json')[k]==read(TEST/'native.json')[k],k
    families=[];nouns=[];templates=[]
    for folder in (TRAIN,TEST):
        allq=lines(folder/'questions.jsonl')
        q=[r for r in allq if r.get('ask','English')=='English']
        families.append({r['family_id'] for r in q});nouns.append({r['noun'].casefold() for r in q})
        templates.append({(r['frame'],r['language'],r['prompt'].replace(r['noun'],'{noun}',1)) for r in q})
    assert not families[0]&families[1] and not nouns[0]&nouns[1] and templates[0]==templates[1] and len(templates[1])==4
    shutil.copyfile(TEST/'questions.jsonl',OUT/'questions.jsonl')
    deps={p.name:file_sha(p) for p in (ENTRY,SCORE,ENTRY.with_name('unaided_bilingual_score.py'),ENTRY.with_name('unaided_colour_score.py'))}
    select=dict(rules=RULES,dependencies=deps,history=file_sha(OUT/'history.json'),train=h['train'],evaluation=h['test'],templates=sorted(templates[0]))
    p=test|dict(title='无档案典型色与模型实际选色的双目标跨运行复核',objective=WHY,principle=RULES['fit'],
        hypothesis='答前原场能在未参与拟合的物名分歧题上区分人类典型色与模型所选颜色。',criteria=RULES['primary'],
        alternatives=RULES['other'],execution_args=['analyse'],entrypoint_sha256=file_sha(ENTRY),
        analysis=test['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest(RULES),
        selection=select,required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);save(OUT/'protocol.json',p);c=Client(token_file=token)
    pf=c.preflight(p);save(OUT/'preflight.json',pf)
    assert any(x['run_id']==h['test'] and 'same_acquisition_key' in x['reasons'] for x in pf['matches'])
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    r=c.start(pf,'unaided-dual-target-'+digest(p)[:19],'analysis_only',WHY,h['test']);save(OUT/'registration.json',r)
    shutil.copyfile(ENTRY,OUT/'test.py');print(r['id'])

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':
        from unaided_dual_target_score import analyse
        analyse()
