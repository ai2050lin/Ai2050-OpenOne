"""Cross-genus transfer of the epithet-final state to the answer-site MLP."""
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode
from colour_unit_community import BASE,ROOT,Client,checked_dir,digest,file_sha,lines,read,save,validate_plan,write_lines

PARENT=BASE/'flower_name_rectangles_v1'
WORK=BASE/'routine-work/run-nqs49n29'
OUT=BASE/'epithet_early_pair_v1'
METHOD='genus-fixed-epithet-early-activation-transfer.v1'
TITLE='同属换种时，种名末位的早期状态能否预报答前 MLP 的变化'
WHY='复用四物种原场，在属名和问法固定的两题间，从种加词末位预测答前 B39 全部单元的有符号激活差，并以词形、静态嵌入及另一属的相同种加词替换作对照。'
RULE=dict(
    material='Filter the published interleaved questions and results by raw case-ID prefix before parsing. Use only discovery and already measured confirm: 24 different families in each. Each has two genera, two epithets, four real species, two wordings. Train discovery frames 0,1; score confirm frames 0,1 (global wording numbers 2,3). Require no shared genus OR epithet across partitions and across independent families; stop if independent-family check fails. No reserve question, result or field enters this analysis. The preliminary layout inspection saw mixed stage metadata, not reserve outputs. Do not treat the previous 196 endpoint panel as within-genus swaps.',
    pairing='Within the originally frozen quartet, hold frame and genus fixed; subtract j=0 endpoint from j=1. Four oriented contrasts per family. Exact same full prefix through genus, equal epithet token count and aligned read positions, identical suffix input after epithet. Independently verify genus-last B0 and B8 vectors bitwise equal across the pair. At B0 verify actual last-epithet vector equals its pinned token embedding. End target is all 17408 native post-gating A at the last prompt token, before down projection. Neither actual colour, answers, truth nor answer-site state may enter held predictors. All outputs including wrong answers eligible for neural endpoint.',
    methods='Use the difference of B8 block-input residuals (after 8 blocks) at last epithet token, before ensuing question. Compare B0 last-token embedding, pooled static embedding over ALL epithet tokens, signed character/boundary 1-3grams hashed with fixed SHA256 into 5120 buckets plus char and token lengths, and zero (same-genus constant). All nonzero models share one signed linear dual ridge predictor, no intercept, no tuning: K=Xtr Xtr^T divided by training mean squared difference norm, lambda=0.05*n_train. No held fitting. On held compare B8 features of the other genus in this quartet for the same ordered epithets (same spelling, wrong genus), and the reciprocal misassignment of the two species within the same genus (sign inversion; directional check only). When the input difference is the zero vector predict zero. Keep all-zero rows, define cosine undefined for zero vectors.',
    gate='>=20 independent connected held families each in two unseen wordings. Primary absolute RMSE across 17408 signed changes per edge, average two genera within frame and both frames per family, then average families. Direction cosine, dot-product positive rate on nonzero predictions, worst unit, and RMSE relative to measured pair RMS per nonzero pair separately. B8 must improve RMSE by >=5% vs each of zero, char, B0, pooled static, and wrong-genus B8 and be better on both wordings against each. Paired family bootstrap seed 3233 10000 draws with Bonferroni one-sided 95% lower bound >0 over five comparisons. Secondary compare same-genus-specific double-difference across the two genera in the held quartet, each frame, vs zero and letter baselines; do not infer species memory from prediction. Conditional descriptive slices same/different natural answer, physically agreeing/incorrect, exact endpoint/source grades; compare typical-colour endpoints only if both species independently cross-source supported and frozen 24 independent physical pairs with correct distinguishable behavior. No thresholds lowered, GPU or new intervention.',
    provenance='Record all questions and responses, endpoint token indices, frame, family, species, external source grade, original scores, location in parent raw shards, output units, held failures and training-only groups; verify centre artifact digests and local 3D samples.')

def opened(name):
    with (WORK/name).open('rb') as f:
        q=[json.loads(l) for l in f if l.startswith((b'{"case_id":"discovery/',b'{"case_id":"confirm/'))]
    assert len(q)==384 and all(r['stage'] in ('discovery','confirm') for r in q)
    return q

def history(token):
    checked_dir(OUT,512*2**20,operation='同属真实种名、早期原场与末层激活预测')
    c=Client(token_file=token);queries=[]
    for field,term in [('method',METHOD),*(('q',t) for t in ['种加词','同属异色','早期读出','属名','同前缀','同种异名','激活预测','末层写入前','分源写入'])]:
        v=c.request('/runs?'+urlencode({field:term,'limit':80}))
        queries.append(dict(query=term,total=v['total'],hits=[(r['id'],r['plan']['title']) for r in v['items']]))
    parents={}
    for name in ['flower_name_rectangles_v1','flower_name_rectangles_v1/source-screen','colour_identity_request_join_v1','colour_name_suffix_value_v1','flower_genus_frame_cross_v1','flower_before_write_v1']:
        folder=BASE/name
        prior=read(folder/'closeout.json')
        raw=name=='flower_name_rectangles_v1'
        if raw: prior=prior['model']
        v=c.request('/runs/'+prior['run']+'/receipt?verify=true');files={a['name']:a['sha256'] for a in v['artifacts']}
        assert v['readback_verified'] and v['receipt_sha256']==prior['receipt'] and files==read(folder/('qwen-readback.json' if raw else 'readback.json'))
        parents[name]=dict(run=prior['run'],receipt=prior['receipt'],files=files)
    save(OUT/'history.json',dict(queries=queries,parents=parents,increment=WHY))
    print([(r['query'],r['total']) for r in queries],flush=True)

def freeze(token):
    h=read(OUT/'history.json'); assert h['queries'][0]['total']==0
    parent=h['parents'][PARENT.name]
    files={f:parent['files'][f] for f in parent['files'] if f.endswith(('-B00-04.npz','-B05-09.npz','-B39.npz'))}
    assert len(files)==12 and all(file_sha(WORK/f)==v for f,v in files.items())
    assert all(file_sha(WORK/f)==parent['files'][f] for f in ['questions.jsonl','case_results.jsonl','protocol.json'])
    q=opened('questions.jsonl');write_lines(OUT/'questions.jsonl',q)
    roles={}
    for r in q:
        for name in [r['genus'].casefold(),r['epithet'].casefold()]:
            roles.setdefault(name,set()).add(r['family_id'])
    assert all(len(v)==1 for v in roles.values())
    qs=file_sha(OUT/'questions.jsonl')
    old=read(WORK/'protocol.json');code=file_sha(Path(__file__))
    deps={n:file_sha(Path(__file__).with_name(n)) for n in ['epithet_pair_forecast.py','colour_community_fields.py']}
    p=old|dict(title=TITLE,objective=WHY,principle=RULE['methods'],criteria=RULE['gate'],
        hypothesis='相同属名内，种名最后一个 token 的早期上下文计算对末层激活差异有独立预测增益。',
        alternatives='静态词形和词嵌入、问法、相同种加词在不同属的通用变化或接近零的实际差异。',
        entrypoint_sha256=code,execution_args=['analyse'],dataset=old['dataset']|dict(id=METHOD,revision=qs,
            questions_file_sha256=qs,content_sha256=qs,case_count=len(q),split_manifest_sha256=digest([(r['case_id'],r['stage'],r['frame']) for r in q]),exposure=RULE['material']),
        analysis=dict(method_version=METHOD,selection=dict(rules=RULE,fields=files,deps=deps,history=file_sha(OUT/'history.json')),
             code_sha256=digest([code,deps]),scoring_sha256=digest(RULE),required_artifact_roles=['native_field','questions','case_results','results']))
    validate_plan(p);save(OUT/'protocol.json',p);c=Client(token_file=token);pf=c.preflight(p);save(OUT/'preflight.json',pf)
    assert not any('same_analysis_key' in r['reasons'] for r in pf['matches'])
    reg=c.start(pf,'epithet-b8-'+digest(p)[:18],'analysis_only',WHY,parent['run']);save(OUT/'registration.json',reg)
    shutil.copyfile(__file__,OUT/'test.py');print(reg['id'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='history':history(sys.argv[2])
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':
        from epithet_pair_forecast import run
        p=read(OUT/'protocol.json');assert (OUT/'registration.json').exists()
        assert file_sha(Path(__file__))==p['entrypoint_sha256'] and all(file_sha(Path(__file__).with_name(n))==v for n,v in p['analysis']['selection']['deps'].items())
        run(p)
