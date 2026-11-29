"""Registered, cross-family forecasts made before the final MLP writes."""
import shutil
import sys
from pathlib import Path
from urllib.parse import urlencode
from colour_unit_community import BASE, ROOT, Client, checked_dir, digest, file_sha, lines, read, save, validate_plan

OUT = BASE/'flower_before_write_v1'
FLOWER = BASE/'flower_native_endpoint_v1'
COMM = BASE/'colour_word_communities_v1'
TITLE = '末层写入前的竞争词能否预报花名回答与逐单元归因'
METHOD = 'flower-prewrite-competition-forecast.v1'
WHY = '仅用写入前的残差与候选词，跨属名家族、跨问法预测真实首词及其全宽连续归因，分开核算已知最终目标和已测中间激活的增益。'
RULE = dict(
    material='196 published open flower prompts. Sort the 49 genus-pair family IDs by SHA256 (canonical digest); alternate into folds 0/1. Four predictions panels: train on the opposite family fold AND the opposite wording. Never fit on a held family or held wording. Open material previously seen in parent analyses, no sealed inputs. One vote per family averaged over its four predictions.',
    selection='Targets are the final emitted first-token ID and the 17408 signed A*d log p(t)/dA endpoint scores from 3230. Use before-write x and native BF16 logits only at prediction time. For top-k restricted readouts, stable descending logits, lowest token ID on ties. Compute softmax only within k+1 candidates including target (k=1,4,16 strongest alternatives); full arm uses all tokens. No final target, post-write residual, actual activation, or final confidence as pre-only features. Forecast endpoint by training mean A times RMSNorm softmax-gradient at x for pre-winner. Baselines zero and mean training endpoint attribution. Train groups keyed by pre-winner, fallback to global training pool if <4 distinct families. Record fit cases and fallback. Auxiliary winner model reranks top 4 by pooled average per-token final-minus-initial logit from training rows, with the identical support rule and tie policy. Compare also its predicted-target full gradient. Diagnostic arms flagged: measured A times pre-full gradient, mean A times pre-full gradient for actual final token, and both; never count as advance forecasts.',
    loss='Absolute component RMSE (primary, family means) and worst unit, signed-vector cosine, sign agreement at the largest absolute true unit, normalized RMSE (divide each row by its training pool mean endpoint RMS). Predeclare full competition vs conditional mean score, zero, and single-rival for attribution. Simultaneous one-sided lower bounds from 10000 paired family bootstrap replicates, seed 3232, Bonferroni for three loss differences. Full must beat each by >=10% and each lower bound >0; >=20 families, better than mean score both wordings. Winner reranker must improve over the pre-winner, family-bootstrap one-sided lower bound >0, improve on both wordings. True-change claim requires >=8 distinct changing families in each wording with unique endpoints. Keep ties, reference errors and actual changed words separately. No intervention or claim about knowledge storage.',
    scope='Known pre/post argmax counts reuse parent study. Underlying mathematical model is a continuous derivative at BF16 states; preserve all competition-dependent residuals. No use of candidate cutoff chosen from outcomes.')

def history(token):
    checked_dir(OUT, 700*2**20, operation='开放花名末层写入前预测')
    c=Client(token_file=token)
    queries=[]
    for field,word in [('method',METHOD),*(('q',w) for w in ['末层写入前','词表竞争','首词竞争','前缀读出','原生全词表','读出敏感度','共归因','连续归因','竞争词'])]:
        r=c.request('/runs?'+urlencode({field:word,'limit':80}))
        queries.append(dict(query=word,total=r['total'],hits=[(v['id'],v['plan']['title']) for v in r['items']]))
    parents={}
    for folder in [FLOWER, BASE/'name_choice_crossfit_v1', COMM, BASE/'colour_activation_readout_v1']:
        b=read(folder/'closeout.json')
        receipt=c.request('/runs/'+b['run']+'/receipt?verify=true')
        files={a['name']:a['sha256'] for a in receipt['artifacts']}
        assert receipt['readback_verified'] and receipt['receipt_sha256']==b['receipt'] and files==read(folder/'readback.json')
        parents[folder.name]=dict(run=b['run'],receipt=b['receipt'],files=files)
    source=read(COMM/'sources.json')['parents']['flower_fields']
    parent=c.request('/runs/'+source['run']+'/receipt?verify=true')
    assert parent['readback_verified'] and parent['receipt_sha256']==source['receipt']
    native={a['name']:a['sha256'] for a in parent['artifacts']}
    names=[f'discovery-{n}-B39.npz' for n in (0,96,192)]
    assert all(native[n]==source['files'][n] for n in names)
    save(OUT/'history.json',dict(queries=queries,parents=parents,source_work=source['work'],raw={n:native[n] for n in names},increment=WHY))
    print([(r['query'],r['total']) for r in queries],flush=True)

def freeze(token):
    h=read(OUT/'history.json')
    assert h['queries'][0]['total']==0
    for folder,names in [(FLOWER,['questions.jsonl','case_results.jsonl',*[p.name for p in FLOWER.glob('full-vocabulary-*.npz')]]),(COMM,['discovery-fields.npz','holdout-fields.npz'])]:
        assert all(file_sha(folder/n)==h['parents'][folder.name]['files'][n] for n in names)
    assert all(file_sha(ROOT/h['source_work']/n)==v for n,v in h['raw'].items())
    shutil.copyfile(FLOWER/'questions.jsonl',OUT/'questions.jsonl')
    q=lines(OUT/'questions.jsonl')
    families=sorted({r['family_id'] for r in q},key=digest)
    assert len(q)==196 and len(families)==49 and all(r['stage']=='discovery' for r in q)
    folds={s:i%2 for i,s in enumerate(families)}
    old=read(FLOWER/'protocol.json')
    code=file_sha(Path(__file__))
    deps={n:file_sha(Path(__file__).with_name(n)) for n in ['flower_before_forecast.py','colour_community_fields.py']}
    qsha=file_sha(OUT/'questions.jsonl')
    plan=old|dict(title=TITLE,objective=WHY,principle=RULE['selection'],criteria=RULE['loss'],
        hypothesis='写入前竞争可以预报末层连续归因；训练组的写入统计可能进一步纠正首词。',
        alternatives='同词平均、第一竞争词、最终目标选择错误、实测中间激活及 BF16 并列。',
        entrypoint_sha256=code,execution_args=['analyse'],dataset=old['dataset']|dict(id=METHOD,revision=qsha,content_sha256=qsha,
            questions_file_sha256=qsha,split_manifest_sha256=digest(folds),exposure=RULE['material']),
        analysis=dict(method_version=METHOD,selection=dict(rules=RULE,folds=folds,dependencies=deps,history=file_sha(OUT/'history.json')),
            code_sha256=digest([code,deps]),scoring_sha256=digest(RULE),required_artifact_roles=['native_field','questions','case_results','results']))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    c=Client(token_file=token);pf=c.preflight(plan);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in m['reasons'] for m in pf['matches'])
    reg=c.start(pf,'prewrite-flower-'+digest(plan)[:18],'analysis_only',WHY,h['parents'][FLOWER.name]['run'])
    save(OUT/'registration.json',reg);shutil.copyfile(__file__,OUT/'test.py')
    print(reg['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='history': history(sys.argv[2])
    elif sys.argv[1]=='freeze': freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':
        from flower_before_forecast import run
        p=read(OUT/'protocol.json')
        assert (OUT/'registration.json').exists() and file_sha(Path(__file__))==p['entrypoint_sha256']
        assert all(file_sha(Path(__file__).with_name(n))==v for n,v in p['analysis']['selection']['dependencies'].items())
        run(p)
