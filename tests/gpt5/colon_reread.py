"""Preflight, freeze and register the direct noun reread at a naturally generated colon."""
from datetime import datetime,timezone
from pathlib import Path
import shutil,sys
from urllib.parse import urlencode
import numpy as np
from neutral_colon_second import D as PARENT,ROOT,read,rows,save,write_rows,digest,file_sha,validate_plan,runtime_identity,Client,checked_dir,COLORS,order
from neutral_colon_score import predict

D=PARENT.parent/'colon_reread_v1'
METHOD='unaided-natural-colon-noun-reread.v1'
TITLE='冒号位置直接回读物名是否推动同物预测的颜色'
WHY='首次在自然首冒号的预测位置屏蔽物名来源；沿用旧词表和预报色对，在全部40层同位匹配旋转剂量，检验身份预测的有符号净效应。'
ARMS=['native','noun','rotated','context','restore']
RULE=dict(
    material='Use Phase 3558 exact natural colon 25 verified by archived first whole-vocab argmax. Select only if previously measured AND the alternate-prompt identity colour mode differs from the matched other-noun mode. Do not choose by actual second colour, initial margin, published effect, or ground truth. Keep all 85 eligible historical holdout families. Discovery matching uses the same earlier rule with all discovery rows from the target hypernym removed, target family never a donor. Keep all eligible discovery cases. Four hash-first discovery cases in an advance pilot; same threshold and no adjustment. Published holdouts are reused in a new manipulation, not previously unopened.',
    intervention='All B0–B39, all query heads. Only the final generated colon query loses keys at the raw noun token indices. Other queries unchanged; no intervention in earlier prompt positions. Preserve the extended left-padded 12x64 prefix and ordinary CUDA BF16 attention kernel with a full-shape boolean mask, recompute softmax over remaining keys. Five trajectories: native, noun-masked, same-position matched rotated increment, equal-length preceding nonnoun-span mask, physical restore (apply noun-masked last query then replace its output by actual unmodified output at that same site before O). Validate exact equality of every other visible token each layer across arms. Fixed context tokens immediately preceding the noun are a secondary span control; record them and their distance and amplitude. Exclude such a span if it touches noun, colon, or padding. Do not interpret amplitude-unmatched control as selective evidence.',
    measure='Separately retain native per-query-head attention mass to the noun and context, float32 independent softmax row checks on noun- and context-masked trajectories (excluded mass zero, row sum tolerance 2e-5); true changes in post-attention residual on the colon at the noun-branch state and delivered control displacement on rotation branch, both relative to that same arm temporarily unedited at each layer. Rotate actual layerwise target displacement by +173 coordinates and flip even signs. On the rotation trajectory try direct BF16 injection and 2 rescalings to match actual norm, keep closest (no outcome used). Capture full vocab BF16 incl. ties, punctuation and basic colour mass for all arms, cumulative root-sum-square displacement and sum of norms. Accumulated moves are not total causal mediation.',
    gate='Before main, require all four discovery pilot cases to have whole native second vocabulary bit-identical to parent, archived natural first 25, all five earlier visible trajectories exact vs native per layer and all vocab restored. Require correct probability masks and L2 matching for all 40 increments: abs ratio error <=.10 if target >=.01, else absolute L2 error <=.01; cumulative norm ratio within .90..1.10 and >=.01. Stop main on any pilot failure. Cases failing same gate later stay visible; no confirmatory inference if <80% or <24 families in either discovery or historic holdout. Prior layout noise may not be waived.',
    outcome='Freeze positive colour A=argmax same noun alternate frame pooled colour scores and negative B=matched donor argmax. M=logsumexp of actual vocab logits for colour A minus same for B. Predict removal will reduce M more than equal-amplitude rotated control (signed E=Mrotated-Mnoun), with raw loss R=Mnative-Mnoun>0. Require both heldout AND discovery: family equal mean E and R have lower two-sided 99% simultaneous bootstrap limits >0 (four tests Bonferroni, 50000 draws seed 3252), median E>0 and a strict majority positive E. Report whole-vocab KL, actual second token, punctuation/basic-colour mass, ties and opposite examples separately. Technical equivalence is not sufficient for colour or memory specificity. No recutting layers if not passed.',
    budget='One layer-streamed local Qwen3-14B CUDA BF16 job; pilot/main only. Up to 2 GiB new D drive data, reserve 20 GiB. No first-step resampling or free continuation; reuse parent native first. No Web or protected lockbox data.')
def search(token):
    checked_dir(D,2048*2**20,operation=TITLE)
    c=Client(token_file=token);queries=[]
    for field,term in [('method',METHOD)]+[('q',s) for s in ('冒号位置','冒号回读','第二词选源','物名回读','自然冒号','同布局')]:
        v=c.request('/runs?'+urlencode({field:term,'limit':100}))
        queries.append(dict(field=field,term=term,total=v['total'],items=[(i['id'],i['plan']['title']) for i in v['items']]))
    pp=read(PARENT/'closeout.json');rc=c.request('/runs/'+pp['run']+'/receipt?verify=true')
    hashes={v['name']:v['sha256'] for v in rc['artifacts']}
    assert rc['readback_verified'] and rc['receipt_sha256']==pp['receipt']
    for n in ['questions.jsonl','case_results.jsonl','protocol.json','forecast-seal.json','blind-forecasts.jsonl','next-history.json','capture.json',*read(PARENT/'capture.json')['files']]:
        assert file_sha(PARENT/n)==hashes[n]
    save(D/'history.json',dict(utc=datetime.now(timezone.utc).isoformat(),queries=queries,old=read(PARENT/'next-history.json'),parent=pp['run'],receipt=pp['receipt'],hashes=hashes,added=WHY))
    print([(q['term'],q['total']) for q in queries])
def freeze(token):
    if (D/'registration.json').exists():return print(read(D/'registration.json')['id'])
    h=read(D/'history.json');assert h['queries'][0]['total']==0
    records=rows(PARENT/'case_results.jsonl');native={r['case_id']:r for r in records};train=[r for r in records if r['measured'] and r['split']=='discovery']
    forecast={r['case_id']:r['forecast'] for r in rows(PARENT/'blind-forecasts.jsonl')}
    qq=[];raw_map={}
    for r in records:
        if not r['measured']:continue
        f=forecast[r['case_id']] if r['split']=='holdout' else predict(r,[x for x in train if x['family']!=r['family']])
        if not f or not f['donor']:continue
        a,b=[int(np.argmax(f['p'][k][:11])) for k in ('identity','matched')]
        if a==b:continue
        donor=native[f['donor']];assert r['family']!=donor['family']
        span=r['span'];ctx=list(range(span[0]-len(span),span[0]));assert min(ctx)>=0 and span==list(range(span[0],span[-1]+1)) and not set(ctx)&set(span)
        ref=r['first_field']
        if ref['file'] not in raw_map:
            with np.load(PARENT/ref['file']) as z:raw_map[ref['file']]=(z['ids'].tolist(),z['logits'].copy())
        ids,arr=raw_map[ref['file']];j=ref['row']
        assert ids[j]==r['case_id'] and int((arr[j].astype(np.uint32)<<16).view(np.float32).argmax())==25 and r['first']==25
        qq.append({k:r[k] for k in ('case_id','family','sense','noun','split','prompt','input_ids','span','first','second_field','first_field')}|
            dict(target=a,rival=b,target_colour=COLORS[a],rival_colour=COLORS[b],donor=donor['case_id'],donor_name=donor['noun'],context_span=ctx,forecast='positive',first_verified=True))
    assert sum(q['split']=='holdout' for q in qq)==85
    pilot=[q['case_id'] for q in sorted((q for q in qq if q['split']=='discovery'),key=lambda q:order('reread3252/'+q['case_id']))[:4]]
    write_rows(D/'questions.jsonl',qq);save(D/'frame.json',dict(rules=RULE,pilot=pilot,selected=len(qq)))
    ds={n:file_sha(Path(__file__).with_name(n)) for n in ('colon_reread.py','colon_reread_native.py','b29_cache_native.py','neutral_colon_score.py','real_object_color_atlas.py')}
    p=read(PARENT/'protocol.json');qh=file_sha(D/'questions.jsonl');entry=file_sha(Path(__file__))
    plan=p|dict(title=TITLE,objective=WHY,hypothesis='屏蔽冒号处对物名的读取，相比同位等幅对照会额外降低同物预测色相对错名色的分差。',principle=RULE['intervention'],alternatives='先前提示位置已携带信息；改变注意力也可能普遍破坏选色或格式。',criteria=RULE['gate']+RULE['outcome'],entrypoint_sha256=entry,execution_args=['run'],
        dataset=p['dataset']|dict(id=METHOD,case_count=len(qq),content_sha256=qh,questions_file_sha256=qh,split_manifest_sha256=file_sha(D/'frame.json'),exposure=RULE['material']),
        acquisition=p['acquisition']|dict(code_sha256=digest(ds),entrypoint_sha256=entry,inputs_sha256=digest([q['input_ids']+[25] for q in qq]),questions_file_sha256=qh,environment_sha256=digest(runtime_identity()),
        generation=dict(script_args=['run'],shape=[12,64],greedy=True,max_new_tokens=2),capture=dict(layers=list(range(40)),targets=[f'B{b}/H{h}' for b in range(40) for h in range(40)],readouts=['colon at step one'],boundary=RULE['measure'])),
        analysis=p['analysis']|dict(method_version=METHOD,selection=RULE|dict(versions=ds,parent=h['receipt']),scoring_sha256=digest(RULE['outcome']),code_sha256=digest(ds)))
    validate_plan(plan);save(D/'protocol.json',plan);c=Client(token_file=token);pf=c.preflight(plan);save(D/'preflight.json',pf)
    assert not any('same_analysis_key' in x['reasons'] for x in pf['matches'])
    reg=c.start(pf,'colon-reread-'+digest(plan)[:18],'new_acquisition',WHY);save(D/'registration.json',reg);shutil.copyfile(Path(__file__),D/'test.py')
    print(reg['id'],len(qq),'pilot',pilot,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='run':
        from colon_reread_native import run
        run()
    else:{'search':search,'freeze':freeze}[sys.argv[1]](sys.argv[2])
