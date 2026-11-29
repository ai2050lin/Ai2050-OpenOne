"""Registered cross-wording test of the same-species-pair activation difference."""
import json
import shutil
import sys
from pathlib import Path
from urllib.parse import urlencode
from colour_unit_community import BASE,ROOT,Client,checked_dir,digest,file_sha,lines,read,save,validate_plan,write_lines
from epithet_early_pair import OUT as PRIOR,PARENT as RECT,WORK as RECT_WORK

ARC=BASE/'flower_genus_frame_cross_v1'
WORK=BASE/read(ARC/'work.json')['path'].split('tests/gpt5/result/')[-1]
OUT=BASE/'epithet_wording_repeat_v1'
TITLE='同一物种对的末层激活差能否在新问法中重现'
METHOD='open-epithet-same-pair-crosswording-b39.v1'
WHY='在六问法资料中比较本物对与另一属相同种加词的答前全宽有向激活差；按问法与家族事先切分，检查训练缩放、双重差及匹配原生首词后的增量。'
RULE=dict(
    material='Allowlist only 48 families from 3233 open questions, no remaining 24 or other sealed panel. Source six-phrasing archive, same snapshot, first generated step, last input token, native BF16 post-gating A. Each rectangle has four attested binomials. Verify same four names and ordered epithets across F1..F6 and source run, exact question/token identity, native row and parent hash. 1152 inputs only. Family labels and phrasing previously exposed; independence for this endpoint is with respect to fitting this forecast.',
    forecast='For each genus and wording, D=A(j=1)-A(j=0). Fixed donor vector V=(D_F1+D_F2)/2. Predict unseen wordings F3,F4,F5,F6 in 24 confirm families. Equal-budget peer uses two donor contrasts of the other genus with the same ordered epithets in the SAME rectangle. Baselines zero, unscaled same and peer, separately calibrated same and peer. Each calibration is one scalar for all coordinates and frames, trained on 24 discovery families using donor F1,F2 to predict F3,F4 only: clip(sum(V*T)/sum(V^2),0,1.5). Additional fixed diagnostics F1-only own and peer, and common half-sum of both genera (four donor edges, explicitly larger budget). Do not use target residual, output, norm, word or correctness in any predictor. No other parameter choice. This is a repeated-measure prediction for known identities, not a prediction for unseen item identities or new causal evidence.',
    metric='Over all 17408 signed native coordinates, score per-edge absolute RMSE, cosine if defined, relative error for nonzero target, worst coordinate (signed observed/predicted), source norms, case/family and natural answers. Family-weighted means and paired bootstrap over 24 full families (10000 draws, seed 3234). Primary same_scaled must improve by >=5% over both peer_scaled and zero, lower simultaneous 95% one-sided bounds >0 (Bonferroni for 2), positive mean improvement against each in every one of the four held wordings; raw same vs raw peer must also improve in both two-frame halves. Require >=20 independent families per wording. Separate actual genus interaction T(genus1)-T(genus0) and direction against scaled own and zero. Keep all four wordings; repeated observations are not independent families.',
    conditions='Descriptive exact first-token matches only after predictions have been saved. Report same vs changed endpoint words for the target pair and external correctness. Record in how many cases the own and peer ordered token-ID pairs are identical in BOTH donor frames. Strict primary semantic-control subpanel additionally requires each ordered pair equal the actual ordered target IDs in BOTH donor frames and for BOTH genera. Test same vs peer unadjusted means and paired family bootstrap conditional on observed eligible edges, weight families equally in each subgroup. Claim separate from full-panel: >=12 different held families, >=24 held contrasts, >=3 wordings, positive >=5% improvement over same-budget scaled peer and conditional 95% lower bound >0. Also show target pairs changing words within strict subpanel and counts; do not infer matched-changing-word specificity unless >=8 independent families. For external colour memory retain the separate 24-family, independently corroborated, correct and differing reference gate. No inference of necessity, sufficiency, or storage.',
    verification='Recompute predictions from BF16 raw bytes, fit scalars and aggregate losses independently; use selective NPZ row reads for any shared shard. Show each question in local 3D including target, actual first tokens, both species, associated donor and peer, original unit values and forecast; discovery and donor questions have no held forecast and have reasons. No GPU, no new generation.')

def allowed_rows(path,families):
    initials=tuple(b'{"case_id":"'+f.encode('ascii')+b'/' for f in families)
    with path.open('rb') as source:
        return [json.loads(line) for line in source if line.startswith(initials)]

def history(token):
    checked_dir(OUT,500*2**20,operation='同物种答前全宽激活差的跨问法复用')
    c=Client(token_file=token);queries=[]
    for field,term in [('method',METHOD),*(('q',t) for t in ['六个问法','同一物种对','同属换种','种加词','激活差','跨问法','共归因','读出敏感度','竞争词','分源写入'])]:
        r=c.request('/runs?'+urlencode({field:term,'limit':100}));queries.append(dict(query=term,total=r['total'],hits=[(v['id'],v['plan']['title']) for v in r['items']]))
    parents={}
    for folder in [ARC,PRIOR,RECT,RECT/'source-screen',BASE/'colour_word_communities_v1',BASE/'colour_activation_readout_v1',BASE/'flower_before_write_v1']:
        close=read(folder/'closeout.json');raw=folder==RECT
        if raw:close=close['model']
        ack=c.request('/runs/'+close['run']+'/receipt?verify=true')
        files={v['name']:v['sha256'] for v in ack['artifacts']}
        assert ack['readback_verified'] and ack['receipt_sha256']==close['receipt'] and files==read(folder/('qwen-readback.json' if raw else 'readback.json'))
        parents[folder.name]=dict(run=close['run'],receipt=close['receipt'],files=files)
    save(OUT/'history.json',dict(queries=queries,parents=parents,increment=WHY))
    print([(r['query'],r['total']) for r in queries],flush=True)

def freeze(token):
    h=read(OUT/'history.json');assert h['queries'][0]['total']==0
    p=read(WORK/'protocol.json');par=h['parents'];qold=lines(PRIOR/'questions.jsonl');families={v['family_id'] for v in qold}
    assert file_sha(PRIOR/'questions.jsonl')==par[PRIOR.name]['files']['questions.jsonl'] and len(families)==48
    assert all(file_sha(WORK/n)==par[ARC.name]['files'][n] for n in ('questions.jsonl','case_results.jsonl','protocol.json'))
    assert all(p['acquisition'][key]==read(RECT_WORK/'protocol.json')['acquisition'][key] for key in ('model_snapshot','tokenizer_sha256','precision'))
    qs=allowed_rows(WORK/'questions.jsonl',families);assert len(qs)==1152 and {q['stage'] for q in qs}=={'discovery','confirm'}
    old={(r['family_id'],r['noun']):r for r in qold}
    for q in qs:
        o=old[q['family_id'],q['noun']]
        assert all(q[k]==o[k] for k in ('stage','i','j','epithet','genus','expected','grade'))
        assert q['g_positions'] and q['e_positions']
    assert len({(q['family_id'],q['i'],q['j'],q['frame']) for q in qs})==1152
    write_lines(OUT/'questions.jsonl',qs);sha=file_sha(OUT/'questions.jsonl')
    dep={n:file_sha(Path(__file__).with_name(n)) for n in ['epithet_repeat_measure.py','epithet_repeat_score.py','colour_community_fields.py']}
    code=file_sha(Path(__file__));sel=dict(rules=RULE,parents={k:v['receipt'] for k,v in par.items()},deps=dep,history=file_sha(OUT/'history.json'))
    plan=p|dict(title=TITLE,objective=WHY,principle=RULE['forecast'],criteria=RULE['metric']+RULE['conditions'],
        hypothesis='同一物对在别的问法下的真实末层变化，比另一属相同种加词的变化更可迁移。',
        alternatives='词形共有的变化、两端实际首词、供体幅度及问法独有的变化。',
        entrypoint_sha256=code,execution_args=['analyse'],dataset=p['dataset']|dict(id=METHOD,revision=sha,content_sha256=sha,
             questions_file_sha256=sha,case_count=len(qs),split_manifest_sha256=digest([(q['case_id'],q['stage'],q['frame']) for q in qs]),exposure=RULE['material']),
        analysis=dict(method_version=METHOD,code_sha256=digest([code,dep]),scoring_sha256=digest(RULE),selection=sel,required_artifact_roles=['questions','case_results','native_field','results']))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    c=Client(token_file=token);pf=c.preflight(plan);save(OUT/'preflight.json',pf);assert not any('same_analysis_key' in v['reasons'] for v in pf['matches'])
    reg=c.start(pf,'wording-repeat-'+digest(plan)[:18],'analysis_only',WHY,par[ARC.name]['run'])
    save(OUT/'registration.json',reg);shutil.copyfile(__file__,OUT/'test.py');print(reg['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':
        from epithet_repeat_measure import run
        p=read(OUT/'protocol.json');assert (OUT/'registration.json').exists() and file_sha(Path(__file__))==p['entrypoint_sha256']
        assert all(file_sha(Path(__file__).with_name(n))==v for n,v in p['analysis']['selection']['deps'].items())
        run(p)
