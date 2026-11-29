"""Does a held item's activation or output sensitivity transfer across object names?"""
import shutil
import sys
from pathlib import Path
from urllib.parse import urlencode
from colour_unit_community import ROOT, BASE, OUT as PARENT, Client, checked_dir, digest, file_sha, lines, read, save, validate_plan, write_lines

OUT=BASE/'colour_activation_readout_v1'
TITLE='同一色词的末层归因由物名激活还是读出敏感度决定'
METHOD='colour-native-activation-readout-factor-transfer.v1'
WHY='同一真实首词与来源下分别保留留出家族的激活或读出导数，预测整层连续归因；与词内平均、真实激活强度和原生首词置信度对照。'


def history(token):
    checked_dir(OUT,512*2**20,operation='复用同词 B39 原场、分离激活与输出敏感度')
    c=Client(token_file=token);queries=[]
    for key,term in [('method',METHOD),*(('q',t) for t in ['乘积归因','读出敏感度','因子交换','条件读出','同一色词','门值','原生首词','共归因','预测选词','颜色或形状','无提示物名'])]:
        resp=c.request('/runs?'+urlencode({key:term,'limit':60}))
        queries.append(dict(query=term,total=resp['total'],hits=[(r['id'],r['plan']['title']) for r in resp['items']]))
    cl=read(PARENT/'closeout.json');ack=c.request('/runs/'+cl['run']+'/receipt?verify=true')
    files={v['name']:v['sha256'] for v in ack['artifacts']}
    assert ack['readback_verified'] and ack['receipt_sha256']==cl['receipt'] and not cl['missing']
    assert len(files)==33 and files==read(PARENT/'readback.json') and all(file_sha(PARENT/n)==h for n,h in files.items())
    assert (ROOT/'research/gpt5/docs/AGI_GPT5_MEMO.md').read_text('utf8').count('<!-- study-key: phase/3230 -->')==1
    control=read(BASE/'colour_identity_request_join_v1/history.json')['records']['3194']
    shape=c.request('/runs/'+control['run']+'/receipt?verify=true')
    assert shape['receipt_sha256']==control['receipt'] and shape['readback_verified']
    plan=read(ROOT/control['folder']/'protocol.json')
    save(OUT/'history.json',dict(queries=queries,run=cl['run'],receipt=cl['receipt'],files=files,
         shape_run=control['run'],shape_capture=plan['acquisition']['capture'],shape_files=control['files'],
         increment=WHY,scope='Method and question searches, parent byte readback, named open negative control; no sealed outcomes.'))
    print([(q['query'],q['total']) for q in queries],flush=True)


if __name__=='__main__' and sys.argv[1]=='history':
    history(sys.argv[2])

RULE=dict(
    material='All 434 direct-naming questions in the open parent. Discard 264 explicit colour-key tasks from primary and from controls. Preserve source, actual first ID and original full answer when available. Same parent model, split, representative and numerical gate. One representative per family, definition inherited: flower genus pair, photo noun sense, mineral structure group. Train on discovery wording 0; evaluate other families wording 1. Average within (source domain, actual first-token ID) with >=4 eligible independent families at both ends and an actual basic-colour first token. No reselection or access to sealed items.',
    derivative='At the frozen output site differentiate log p(actual first token) in the continuous final RMSNorm/linear readout evaluated at native BF16 y and p, through native Wdown. Derive g explicitly also at A=0. Reconstruct A*g against all archived 17408 signed scores; require max absolute error <=1e-5 and row RMS error <=1e-6 per eligible row, failure aborts scientific panel. Original 14 failed spelling-score checks remain excluded where applicable. Full native flower scores, parent CPU BF16 reconstruction for other panels, same 4096 weight tiles. Track actual ID, native gain, uncertainty, zeros and nonfinite values.',
    predictors='Fix same-token, same-domain discovery mean vectors a,g,s; no target-family/target-frame fitting. Four key forecasts are mean(s), mean(a)*mean(g), A_case*mean(g) (only A), mean(a)*g_case (only g). Additional fixed baselines mean(s) scaled by new A RMS / mean training RMS, mean(s) scaled by q/mean(q), product of both scales, and zero. q=(1-p_actual)/r where r is RMSNorm denominator. Disentangle gradient magnitude from direction by learning mean(g/q) on discovery, predict A_case*q_case*mean(g/q). q<=1e-9 omits this diagnostic only. Also report replacing activation magnitude on g-only: mean(a)*g_case*RMS(A_case)/mean(RMS(A)). Mixing measured factors is an offline prediction, not a weight edit or a model counterfactual. Inputs include observed colour token and source; g includes the measured final state. Use true A*g only as numerical identity and target.',
    loss='Compute RMSE on all 17408 signed components, plus per-row cosine and squared residual energy. Primary loss divides row RMSE by discovery mean of true row RMS within exact token/source. Average equally over rows within cell, then equally over eligible cells. Retain worst absolute coordinate and worst row for every forecast. Independently report exact first-word/reference agreement and errors without claiming complete answers where missing.',
    gate='No directional winner unless >=20 distinct held families, >=2 domains with >=8 families each, >=2 actual colours. To support only-A or only-g it must reduce macro normalized RMSE by >=10% relative to the other and each frozen simple baseline (zero, mean s, product of means, and three strength-scaled means); paired stratified family bootstrap 10000 seed 3231 gives familywise Bonferroni-adjusted 95% lower bounds >0 for all 14 directed comparisons, and lower error than the opposite method in each eligible domain. Separately evaluate whether A plus scalar q and the frozen derivative direction predicts better than only A and only g; report improvements as descriptive secondary, not as passing primary. Report exact interaction (A-a)*(g-gbar) and norm, without assigning causality or additive variance shares. An exact source/true-token negative semantic comparison needs >=12 independent families per condition and task with native A and final residual, no explicit examples/answers. Keep underpowered, unmatched and missing controls.')


def freeze(token):
    h=read(OUT/'history.json'); assert h['queries'][0]['total']==0
    q=[r for r in lines(PARENT/'questions.jsonl') if r['assignment']=='name']
    assert len(q)==434
    write_lines(OUT/'questions.jsonl',q); sha=file_sha(OUT/'questions.jsonl')
    old=read(PARENT/'protocol.json'); code=file_sha(Path(__file__))
    deps={n:file_sha(Path(__file__).with_name(n)) for n in ('colour_factor_measure.py','colour_factor_forecast.py','colour_community_fields.py')}
    sel=dict(rules=RULE,method_files=deps,parent_receipt=h['receipt'],history=file_sha(OUT/'history.json'))
    plan=old|dict(title=TITLE,objective=WHY,principle=RULE['derivative'],criteria=RULE['gate'],
        hypothesis='在固定来源和实际首词下，跨物名的末层激活与读出敏感度，预测逐题连续归因的能力不同。',
        alternatives='词本身的平均方向、置信度、整体激活强度和两因子的同时变化可能解释结果。',
        entrypoint_sha256=code,execution_args=['analyse'],
        dataset=old['dataset']|dict(id=METHOD,revision=sha,content_sha256=sha,case_count=len(q),questions_file_sha256=sha,
            split_manifest_sha256=digest([(r['case_id'],r['split'],r['representative']) for r in q]),exposure=RULE['material']),
        analysis=dict(method_version=METHOD,selection=sel,code_sha256=digest([code,deps]),scoring_sha256=digest(RULE),required_artifact_roles=['native_field','questions','case_results','results']))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    c=Client(token_file=token);pf=c.preflight(plan);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in r['reasons'] for r in pf['matches'])
    reg=c.start(pf,'colour-factor-'+digest(plan)[:18],'analysis_only',WHY,h['run'])
    save(OUT/'registration.json',reg);shutil.copyfile(__file__,OUT/'test.py')
    print(reg['id'],len(q),flush=True)


if __name__=='__main__' and sys.argv[1]=='freeze':
    freeze(sys.argv[2])
if __name__=='__main__' and sys.argv[1]=='analyse':
    from colour_factor_measure import measure
    from colour_factor_forecast import fit, evaluate
    from colour_community_fields import prepare
    p=read(OUT/'protocol.json');s=p['analysis']['selection']
    assert (OUT/'registration.json').is_file() and file_sha(Path(__file__))==p['entrypoint_sha256']
    assert all(file_sha(Path(__file__).with_name(n))==h for n,h in s['method_files'].items())
    inputs=prepare(read(PARENT/'protocol.json'))
    measure(inputs,'discovery')
    fit()
    measure(inputs,'holdout')
    evaluate()
