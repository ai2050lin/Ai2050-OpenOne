"""Register frozen coordinate-wise predictions on the archived flower comparisons."""
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from colour_unit_community import BASE,Client,checked_dir,digest,file_sha,read,save,validate_plan

OUT=BASE/'colour_unit_gain_v1'
RAW=BASE/'epithet_wording_repeat_v1'
CONDITIONAL=BASE/'colour_word_residual_v1'
TITLE='跨问法重复的物种差异集中在哪些末层单元'
METHOD='qwen14b-native-squared-forecast-gain-concentration.v1'
WHY='沿用原始与去同词均值的两个冻结预测器，把本物对相对另一属的平方误差改善精确分到每个B39单元，检验少数单元的份额、同方差对照和其余单元的恢复能力。'
RULE={
 'field':'Reuse open parent 3234 and 3235, same snapshot, first generated step at last input token, B39 A, 1152 exact real prompts / 48 families / six frames. Do not access any other materials. No new model forward. Post-hoc conditional on first target word when subtracting means; no intervention. Preserve 4 strict edges in one family and external 0 of 24 eligible physical families.',
 'discovery':'Select separately for raw and residual, on discovery families and F5,F6 only (96 edges). Reuse original global predictor slopes calibrated on discovery F3,F4. Genuine group means for discovery exclude all cases of the target family, same keys/support as parent. F1,F2 are donors. Do not rank from previous published extremes. Write and hash selections before evaluating 192 same parent held contrasts (24 families, F3-F6); already open inputs, not independent blind box.',
 'measure':'For each coordinate native index i and comparison, target t and two fixed forecasts o,p. b_i=(t_i-p_i)^2-(t_i-o_i)^2. Sum across coordinates; within each family average comparisons equally, then equal families. Report original parent RMSE gaps separately. Tie-break by ascending native index. Positive b favors own pair. Rank on discovery signed mean b_i. Nested budgets 1,4,16,32; top32 primary, smaller budgets descriptive. Same signed gain on complement and positive/negative coordinate mass. Fractions only if denominator positive. Separately estimate positive mass over the across-family mean vector. Report groups and per-frame/family sign disagreement, leave-one-family dependence, worst loss and contribution, negative examples.',
 'controls':'Discovery variance is population variance of actual target changes across the 96 discovery contrasts. Compare equal count k largest variance (eligible for overlap), and 128 fixed uniform sets of k without replacement from all units, seed 3236. For each candidate among k descending rank, find closest unused noncandidate log variance within +/- log(1.25), tie native index; also report 128 randomized matched alternatives choosing uniformly from remaining qualifying controls in same order. If no match, record candidate unmatched and compare only matched candidate subgroups separately; strongest-control claim requires all k matched in every draw. Same frozen controls used untouched in all held frames. No silent substitution for unmatched extremes.',
 'gates':'Retain prior RMSE criteria separately. Prespecified primary concentration: top32 holds >50% of all net signed benefit in raw AND residual, positive total and candidate in all four frames each, simultaneous family-bootstrap lower bounds >0 for mean(candidate - 0.5*total) and total in both fields (.0125 one-sided, 10000 draws of families with replacement seed 3236). Test remaining benefit independently: lower >0 in each field at .025 plus all frames positive. Beyond amplitude: all 32 matched, all frames candidate better than top-variance and closest matched, averaged gain above 95th percentile of matched and unrestricted random sets, positive simultaneous paired family lower at .0125 for candidate minus variance and closest controls in both fields. Report failed gates and support. Summarize each arm with errors in native squared units; selectors cannot establish colour specificity, causal necessity or physical memory.',
}
FILES={RAW:('questions.jsonl','pairs.jsonl','fit.json','native.npz'),CONDITIONAL:('protocol.json','questions.jsonl','case_results.jsonl','native.npz','fit.json','residual-edges.jsonl','held-means.npz','conclusion.json','物品原值-3D.html')}
DEPS=['colour_gain_measure.py','colour_gain_evaluate.py','colour_residual_fit.py','colour_community_fields.py']

def history(token):
    checked_dir(OUT,450*2**20,operation=TITLE)
    client=Client(token_file=token)
    queries=[]
    for field,s in [('method',METHOD),*(('q',s) for s in ('平方误差','预测优势','收益集中','逐单元误差','同方差','最坏单元','去均值','同一物种对','共同归因','随机单元'))]:
        r=client.request('/runs?'+urlencode({field:s,'limit':70}))
        queries.append(dict(query=s,total=r['total'],hits=[(v['id'],v['plan']['title']) for v in r['items']]))
    parents={}
    for folder in [RAW,CONDITIONAL,BASE/'colour_word_communities_v1',BASE/'epithet_early_pair_v1']:
        old=read(folder/'closeout.json')
        ack=client.request('/runs/'+old['run']+'/receipt?verify=true')
        hashes={a['name']:a['sha256'] for a in ack['artifacts']}
        assert ack['readback_verified'] and ack['receipt_sha256']==old['receipt'] and hashes==read(folder/'readback.json')
        parents[folder.name]=dict(run=old['run'],receipt=old['receipt'],files=hashes)
    save(OUT/'history.json',dict(queries=queries,parents=parents,increment=WHY))
    print([(q['query'],q['total']) for q in queries],flush=True)

def freeze(token):
    h=read(OUT/'history.json')
    assert h['queries'][0]['total']==0
    for folder,files in FILES.items():
        assert all(file_sha(folder/n)==h['parents'][folder.name]['files'][n] for n in files)
    old=read(CONDITIONAL/'protocol.json')
    shutil.copyfile(CONDITIONAL/'questions.jsonl',OUT/'questions.jsonl')
    code=file_sha(Path(__file__))
    deps={n:file_sha(Path(__file__).with_name(n)) for n in DEPS}
    p=old|dict(title=TITLE,objective=WHY,hypothesis='在两种测量口径下，发现期冻结的32个单元承担留出家族超过一半的净预测收益。',alternatives='高方差、大幅值、选词倾向及不依赖单元身份的分散重复。',
      principle=RULE['measure'],criteria=RULE['gates'],entrypoint_sha256=code,execution_args=['analyse'],
      dataset=old['dataset']|dict(id=METHOD,exposure=RULE['field']),
      analysis=dict(method_version=METHOD,code_sha256=digest([code,deps]),scoring_sha256=digest(RULE),
        selection=dict(rules=RULE,deps=deps,parents={n:v['receipt'] for n,v in h['parents'].items()},history=file_sha(OUT/'history.json')),
        required_artifact_roles=['questions','case_results','native_field','results']))
    validate_plan(p);save(OUT/'protocol.json',p)
    client=Client(token_file=token);pf=client.preflight(p);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    r=client.start(pf,'unit-gain-'+digest(p)[:18],'analysis_only',WHY,h['parents'][CONDITIONAL.name]['run'])
    save(OUT/'registration.json',r);shutil.copyfile(__file__,OUT/'test.py');print(r['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':
        from colour_gain_measure import run
        p=read(OUT/'protocol.json')
        assert read(OUT/'registration.json')['id'] and file_sha(Path(__file__))==p['entrypoint_sha256']
        assert all(file_sha(Path(__file__).with_name(n))==v for n,v in p['analysis']['selection']['deps'].items())
        run()
