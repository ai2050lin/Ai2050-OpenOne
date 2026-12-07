"""Cross-check restored object experiments and compare U6198 to same-layer controls during colour and shape naming."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import urlencode

import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer
import matched_object_word_competition as prev
from matched_colour_first_report import (matched,CENTER,TOKEN_FILE,MDL,Center,Client,assert_closed,checked_dir,read,save,
    file_sha,digest,readback,validate_plan,write_questions,lines,colour,snapshot)

ROOT=matched.BASE
OUT=ROOT/'u6198_wording_controls_v1'
REPAIRED=ROOT/'routine-work/run-a14e8pwn'
WHITE=ROOT/'white_source_shape_field_discovery_v1'
FIRST=ROOT/'white_source_shape_field_calibration_v1'
HERE=matched.HERE
SCRIPT=Path(__file__).resolve()
VIEW=SCRIPT.with_suffix('.html')
RUN='u6198-wording-controls-v1'
METHOD='u6198-wording-controls.v1'
U=6198
ARMS=('recall','copy','shape','foil')
RULE=dict(
 question='Does the large B36/U6198 wording response extend beyond the index nouns, and is it selectively larger during memory-based colour naming than the same object under shape or copied-colour instructions? Use fixed native post-SiLU product A at the final input position. No new GPU run.',
 corrected='Apply Phase 3740 original comparison gate to EACH of 11 archived wrong questions in the fixed-[12,64] acquisition. Input IDs, prompt, reference, snapshot and tokenizer must match. A true edit arm needs restoring every block and whole logits, edit dose >=0.01 and rotated/edit within [.90,1.10]. To port to old question ALSO require exact free first ID and maximum difference over 11 native grouped logits <=.05. Record within-layout and across-layout results separately. Use B36 eight-unit, B39 four-unit, original learned8 and static8 separately. Training-only rows have no interventions; read learned, fixed, static group signed training attribution and L1 fraction only if the case has original full B39 trace. Archive the original most-competitive-group objective distinctly from the specific standalone word. No new cause claim for U6198 or an unrecorded contrast.',
 coda='Use all formerly opened Single-object prompts of the corrected acquisition excluding every object ID or normalized literal name in the 106-object index, both frames exactly once; no category guarantee or new blind evidence. Within eight B36 units report which has maximum absolute A change (tie explicitly). Report stable reference-token, stable other basic-colour, switch between human reference and other named colour, and other cases separately. For reference/wrong switches, use actual wrong-token vs canonical reference output rows, calculate each unit direct raw write change, compare positivity with seven sibling units, and preserve all rows. Nominate directional marker only with >=12 switches and >=75% pointing to the reference, neither grants causality.',
 white='Reuse only open white field rows. Remove all index names (normalized punctuation/space/case) and WordNet offsets, require a full 2-frame by 4-arm family to score. Sort remaining family IDs by SHA256 of frozen salt u6198-white-v1 plus ID. Every third starting from zero is calibration, rest are object-disjoint descriptive evaluation, all previously opened. Use last prompt token. Check positions/input identities, capture ledger and BF16 array geometry. Primary eligible evaluation requires original behaviour-qualified family, recall and copy both frames emit same white token, shape first and entire shape answer agree between frames. Foil separate. Preserve unqualified and every nonmatching family. Statement about white specific to these templates, explicit pending record, archive copy states colour. Exclude full 106 index for all new comparisons.',
 controls='Estimate per-unit RMS and fraction |A|>=1 across eight rows per calibration family. Match B36 units to U6198 at relative RMS within 20% and activation frequency within .10. Pick up to 32 nearest by (log(rms_i/rms_u)/log(1.2))^2+((freq_i-freq_u)/.10)^2 then index; exclude 6198. Need >=16 controls. Evaluate same matched units on held families. For each unit/arm take abs(A_frame1-A_frame0), then recall-minus-shape and recall-minus-copy within each object. For each contrast separately require >=16 eligible objects, >=75% strictly positive, median >=1, strictly greater than 95th percentile of matched unit medians and two-sided paired sign p*2<=.05 (ties dropped from p only). Both contrasts required. Retain other 17407 unit aggregate rankings, all eligible per-family controls, stable output strata, effect and dose separately. No arm proves generic wording effects in all languages.',
 budget='CPU and disk only, no forward, no interventions, no lockbox or confirm material. Formal causal gate and older 64 new families / 24 shape pairs remain in force.')


def source_paths():
    white_rows=read(WHITE/'case_results.json')
    return [(prev.OUT,['protocol.json','questions.jsonl','case_results.jsonl','conclusion.json']),
            (prev.report.OUT,['questions.jsonl','protocol.json']),
            (matched.OUT,['material-freeze.json']),
            (REPAIRED,['protocol.json','test.py','questions.jsonl','case_results.jsonl','training-attribution.npz','test.npz','validation.npz','frozen-units.json','conclusion.json']),
            (WHITE,['questions.jsonl','protocol.json','case_results.json','conclusion.json']+sorted({r['artifact'] for r in white_rows if 'artifact' in r})),
            (FIRST,['native-00.npz','protocol.json'])]


def search():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    proof={}
    for key,term in [('method',METHOD),('q','U6198'),('q','同物换问法'),('q','同形状'),('q','全层双归因'),('method','real-object-color-native-recovery.v1')]:
        res=cli.request('/runs?'+urlencode({key:term,'limit':100}))
        proof[term]=dict(total=res['total'],matches=[[r['id'],r['plan']['title']] for r in res['items']])
    sources={}
    for dr,names in source_paths():
        loc=read(dr/'server-receipt.json')
        try:
            receipt=cli.request('/runs/'+loc['run_id']+'/receipt?verify=true')
            assert receipt['receipt_sha256']==loc['receipt_sha256'] and receipt['readback_verified']
            status='current_verified'
        except RuntimeError as err:
            if 'archive HTTP 404 at ' not in str(err):raise
            receipt=loc;status='historical_receipt_current_404'
        hashes={r['name']:r['sha256'] for r in receipt['artifacts']}
        files={}
        for i,name in enumerate(names):
            assert file_sha(dr/name)==hashes[name]
            files[name]=hashes[name]
            if i%8==0:print('Verified',dr.name,i+1,'/',len(names),flush=True)
        sources[dr.name]=dict(run=loc['run_id'],receipt=loc['receipt_sha256'],state=status,files=files)
    if not (OUT/'centre-search.json').exists():save(OUT/'centre-search.json',proof|dict(sources=sources))
    print({k:v['state'] for k,v in sources.items()},flush=True)


def label(s):
    return ' '.join(''.join(c if c.isalnum() else ' ' for c in s.casefold()).split())


def roster():
    indexed=lines(prev.report.OUT/'questions.jsonl')
    items=read(matched.OUT/'material-freeze.json')['items']
    previous={q['case_id'] for q in indexed}
    objects=[v for v in items if set(v['ids'])&previous]
    assert len(objects)==106 and {cid for o in objects for cid in o['ids']}==previous
    names={label(r['noun']) for r in indexed};ids={i['id'] for i in objects};ss={i['offset'] for i in objects}
    cq=lines(REPAIRED/'questions.jsonl');wq=lines(WHITE/'questions.jsonl')
    co=sorted({q['id'] for q in cq if q['id'] not in ids and label(q['noun']) not in names})
    fam=defaultdict(list)
    for q in wq:fam[q['family_id']].append(q)
    white=[];excluded={}
    for fid,qs in fam.items():
        if fid in ss or any(label(q['noun']) in names for q in qs):
            excluded[fid]='index noun or WordNet sense';continue
        if len(qs)!=8 or {(q['arm'],q['frame']) for q in qs}!={(a,f) for a in ARMS for f in (0,1)}:
            excluded[fid]='incomplete family';continue
        white.append(fid)
    white.sort(key=lambda s:sha256(('u6198-white-v1'+s).encode()).hexdigest())
    return dict(coda=co,calibration=white[::3],evaluation=[g for i,g in enumerate(white) if i%3],excluded_white=excluded,
                index_ids=sorted(ids),index_names=sorted(names),index_offsets=sorted(ss))


def register():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    proof=read(OUT/'centre-search.json');plan=read(REPAIRED/'protocol.json')
    assert proof['sources'][REPAIRED.name]['state']==proof['sources'][prev.OUT.name]['state']=='current_verified'
    assert snapshot(MDL)==plan['acquisition']['model_snapshot'] and file_sha(MDL/'tokenizer.json')==plan['acquisition']['tokenizer_sha256']
    for dr in (WHITE,FIRST,prev.OUT):
        acq=read(dr/'protocol.json')['acquisition']
        assert all(acq[k]==plan['acquisition'][k] for k in ['model_snapshot','tokenizer_sha256','precision'])
    split=roster();save(OUT/'roster.json',split)
    code={p.name:file_sha(p) for p in (SCRIPT,VIEW,Path(prev.__file__))}
    spec=dict(rules=RULE,source_hashes=proof['sources'],roster=file_sha(OUT/'roster.json'),code=code,unit=U,block=36,
              candidates=plan['analysis']['selection']['units'],gpu_seconds=0)
    plan.update(title='无档案物名换式的 U6198：等形状原始干预、同输出白色抄写与同物形状对照',
        objective=RULE['question'],hypothesis='A stronger wording response in recall than both controls generalizes beyond original nouns and amplitude/frequency-matched B36 units.',
        principle=RULE['white'],criteria=RULE['controls']+' '+RULE['corrected'],alternatives='Generic wording response, output-token competition or a large activation norm.',
        analysis=dict(method_version=METHOD,code_sha256=digest(code),selection=spec,scoring_sha256=digest(RULE),
                      required_artifact_roles=['case_results','questions','results','native_field','protocol','script','log','reproducibility']))
    validate_plan(plan)
    if not (OUT/'registration.json').exists():
        assert proof[METHOD]['total']==0 and not cli.request('/runs?method='+METHOD+'&limit=1')['total']
        pre=cli.preflight(plan);rid=proof['sources'][REPAIRED.name]['run']
        assert any(m['run_id']==rid and 'same_acquisition_key' in m['reasons'] for m in pre['matches'])
        save(OUT/'preflight.json',pre);save(OUT/'protocol.json',plan)
        reg=cli.start(pre,RUN,'analysis_only','校验已存等形状干预并在排除索引物体后的全 B36 原场比较 U6198 的换式反应。',rid)
        assert reg['plan_sha']==digest(plan);save(OUT/'registration.json',reg)
    assert digest(plan)==digest(read(OUT/'protocol.json'))
    print('Frozen',len(split['coda']),len(split['calibration']),len(split['evaluation']),flush=True)


def repaired_records(questions,outputs,cases,tok,units):
    byid={q['case_id']:q for q in questions};rby={r['case_id']:r for r in outputs}
    original={r['case_id']:r for r in lines(prev.report.OUT/'questions.jsonl')}
    history=lines(prev.OUT/'case_results.jsonl');summary=read(REPAIRED/'conclusion.json');arms=summary['arms']
    chosen=read(REPAIRED/'frozen-units.json')['units']
    group_ids={'learned8':chosen['learned8'],'static8':chosen['static8'],'b39':units['39']}
    with np.load(REPAIRED/'training-attribution.npz',allow_pickle=False) as buf:
        attr=dict(zip(buf['ids'].tolist(),buf['scores'],strict=True))
    rows=[]
    for h in history:
        cid=h['case_id'];q=byid[cid];old=original[cid];r=rby[cid]
        assert r['input']==q['prompt']==old['prompt'] and q['input_ids']==old['input_ids'] and q['expected']==old['reference']
        ids=r['top'];native=r['scores'][0];gap=float(np.max(np.abs(np.subtract(native,old['scores']))))
        record=dict(kind='repair',case_id=cid,noun=q['noun'],frame=q['frame'],split=q['split'],prompt=q['prompt'],input_ids=q['input_ids'],
            reference=h['reference'],rival=h['rival'],first_old=old['first'],first_new=ids[0],word=tok.decode([ids[0]]),
            score_drift=gap,old_scores=old['scores'],new_scores=native,within_restored=r['restored'],arms={},attribution=None)
        for key in ('b36','b39','learned8','static8'):
            if len(ids)==1:
                record['arms'][key]=dict(available=False,reason='training had gradient measurement only');continue
            e,c,ph=[arms.index(k) for k in (key,key+'_ctrl','physical')]
            de,dc=r['doses'][key];dose=bool(de>=.01 and .9<=dc/de<=1.1)
            layout=bool(r['restored'] and ids[0]==ids[ph] and dose)
            cross=bool(layout and ids[0]==old['first'] and gap<=.05)
            i,j=[matched.COLORS.index(z) for z in [h['reference'],h['rival']]]
            record['arms'][key]=dict(available=True,within_layout=layout,cross=cross,dose_ok=dose,doses=[de,dc],
                tokens=[ids[a] for a in [0,e,c,ph]],words=[tok.decode([ids[a]]) for a in [0,e,c,ph]],
                group_margins=[r['scores'][a][i]-r['scores'][a][j] for a in [0,e,c,ph]],
                cross_rescue=bool(cross and ids[e]==h['ref_id'] and ids[c]==ids[0]))
        if cid in attr:
            v=attr[cid].astype(float);assert len(v)==17408
            denom=np.abs(v).sum();ranks=np.argsort(-np.abs(v),kind='stable')[:8]
            record['attribution']=dict(top_units=ranks.tolist(),signed=v[ranks].tolist(),l1=float(denom),
                groups={k:dict(units=us,values=v[us].tolist(),signed_sum=float(v[us].sum()),l1_share=float(np.abs(v[us]).sum()/denom) if denom else None) for k,us in group_ids.items()})
        cases.append(q)
        rows.append(record)
    return rows


def coda_records(qs,outputs,split,units,tok,cases):
    rby={r['case_id']:r for r in outputs}
    gua={}
    for file in ('training-attribution.npz','test.npz','validation.npz'):
        with np.load(REPAIRED/file,allow_pickle=False) as buf:
            for cid,v in zip(buf['ids'].tolist(),buf['gua36'],strict=True):
                assert cid not in gua;gua[cid]=v.astype(float)
    groups=defaultdict(list)
    for q in qs:
        if q['id'] in split['coda']:groups[q['id']].append(q)
    idx=units['36'].index(U);matrix=matched.native.branch.old.base.organ.matrix
    gamma=matrix('model.norm.weight');wdown=prev.read_columns(36,units['36'])
    rows=[]
    for oid,family in sorted(groups.items()):
        qs2=sorted(family,key=lambda q:q['frame'])
        assert [q['frame'] for q in qs2]==[0,1]
        ids=[q['case_id'] for q in qs2];rs=[rby[i] for i in ids]
        assert all(r['input']==q['prompt'] and r['frame']==q['frame'] for q,r in zip(qs2,rs))
        first=[r['top'][0] for r in rs];words=[tok.decode([i]) for i in first];ref=qs2[0]['expected']
        refid=tok.encode(' '+ref,add_special_tokens=False).ids
        assert len(refid)==1
        refid=refid[0];known=[colour(w) for w in words]
        correct=[t==refid for t in first]
        if all(correct):kind='stable_reference'
        elif first[0]==first[1] and known[0] is not None and known[0]!=ref:kind='stable_other_colour'
        elif sum(correct)==1 and all(known) and known[1 if correct[0] else 0]!=ref:kind='switch'
        else:kind='other'
        gu=np.stack([gua[i] for i in ids]);diff=gu[1,:,2]-gu[0,:,2]
        winners=np.flatnonzero(np.abs(diff)==np.max(np.abs(diff)))
        row=dict(kind='coda',panel=kind,case_id=oid,noun=qs2[0]['noun'],ids=ids,reference=ref,top=first,words=words,units=units['36'],
            gua=gu.tolist(),delta_A=diff.tolist(),largest_units=[units['36'][i] for i in winners],single_largest=len(winners)==1 and int(winners[0])==idx,
            delta_write=None)
        if kind=='switch':
            pos=correct.index(True);wrong=first[1-pos]
            axis=(matrix('lm_head.weight',[refid])[0]-matrix('lm_head.weight',[wrong])[0])*gamma
            row['delta_write']=((axis@wdown)*diff*(1 if pos else -1)).tolist()
        cases.extend(qs2);rows.append(row)
    return rows


def white_records(split,tok,cases):
    qby={q['case_id']:q for q in lines(WHITE/'questions.jsonl')}
    ids=sorted(cid for cid,q in qby.items() if q['family_id'] in split['calibration']+split['evaluation'])
    loc={cid:i for i,cid in enumerate(ids)}
    packed=np.empty((len(ids),17408),dtype=np.uint16);seen=set()
    ledger=read(WHITE/'case_results.json');shards=defaultdict(list)
    for r in ledger:
        cid=r['case_id']
        if cid not in loc:continue
        folder,name=(WHITE,r['artifact']) if 'artifact' in r else (FIRST,r['parent_native_values']['name'])
        shards[folder/name].append(r)
    start=time.monotonic()
    for file,rs in sorted(shards.items()):
        with np.load(file,allow_pickle=False) as data:
            cids=data['ids'].tolist();a=data['a'];assert a.dtype==np.uint16 and a.shape==(len(cids),40,3,17408)
            for r in rs:
                cid=r['case_id'];q=qby[cid];i=r['artifact_row']
                assert cid==cids[i] and cid not in seen
                assert q['token_sites'][2]==len(q['input_ids'])-1
                if 'first' in r:assert r['first']==q['original_first'] and r['token_sites']==q['token_sites']
                packed[loc[cid]]=a[i,36,2];seen.add(cid)
        t=time.monotonic()-start
        print(f'B36 read {len(seen)}/{len(ids)}; elapsed {t:.1f}s, ETA {t*(len(ids)-len(seen))/len(seen):.1f}s',flush=True)
    assert seen==set(ids)
    np.savez_compressed(OUT/'white-B36-answer.npz',ids=np.array(ids),A_bf16=packed)
    vals=(packed.astype('uint32')<<16).view('float32')
    assert np.isfinite(vals).all()
    train=vals[[loc[c] for c in ids if qby[c]['family_id'] in split['calibration']]].astype(np.float64)
    rms=np.sqrt(np.mean(train**2,axis=0));freq=np.mean(np.abs(train)>=1,axis=0)
    assert rms[U]>0
    ratio=rms/rms[U];delta=freq-freq[U]
    pool=[int(i) for i in np.flatnonzero((ratio>=.8)&(ratio<=1.2)&(np.abs(delta)<=.10)) if i!=U]
    pool.sort(key=lambda i:((np.log(ratio[i])/np.log(1.2))**2+(delta[i]/.1)**2,i))
    controls=pool[:32];us=[U]+controls
    panels={};rows=[];all_deltas=[]
    for g in split['calibration']+split['evaluation']:
        qs=[qby[c] for c in ids if qby[c]['family_id']==g]
        by={(q['frame'],q['arm']):q for q in qs}
        order=[by[f,a] for a in ARMS for f in (0,1)]
        first=[q['original_first'] for q in order]
        stable_white=len(set(first[:4]))==1 and colour(tok.decode([first[0]]))=='white'
        stable_shape=(first[4]==first[5] and order[4]['archived_output']==order[5]['archived_output'])
        qual=all(q['behavior_qualified_family'] for q in qs)
        reasons=[k for k,v in [('original_behaviour_gate',qual),('stable_white',stable_white),('stable_shape',stable_shape)] if not v]
        x=vals[[loc[q['case_id']] for q in order]].reshape(4,2,-1)
        diffs=np.abs(x[:,1,:]-x[:,0,:]).astype(float)
        phase='calibration' if g in split['calibration'] else 'evaluation'
        if phase=='evaluation' and not reasons:all_deltas.append(diffs)
        ids_here=[q['case_id'] for q in order]
        rows.append(dict(kind='white',case_id=g,noun=qs[0]['noun'],phase=phase,eligible=not reasons,reasons=reasons,
            arms=ARMS,ids=ids_here,units=us,first=first,outputs=[q['archived_output'] for q in order],A=x[:,:,us].tolist(),abs_delta=diffs[:,us].tolist()))
        cases.extend(order)
    summary=dict(eligible=len(all_deltas),available_controls=len(pool),controls=controls,candidate_rms=float(rms[U]),candidate_frequency=float(freq[U]),
                 calibration=len(split['calibration']),evaluation=len(split['evaluation']),contrasts={})
    if all_deltas:
        ds=np.stack(all_deltas);summaries={}
        for ix,a in enumerate(ARMS):
            summaries[a]=np.median(ds[:,ix,:],axis=0)
        for i,a in [(1,'copy'),(2,'shape')]:
            effect=ds[:,0,:]-ds[:,i,:]
            med=np.median(effect,axis=0);null=med[controls]
            v=effect[:,U];n=len(v);pos=int((v>0).sum());neg=int((v<0).sum())
            p=float(binomtest(pos,pos+neg,.5).pvalue) if pos+neg else 1.
            q95=float(np.quantile(null,.95)) if len(null) else None
            passed=bool(n>=16 and len(controls)>=16 and pos>=.75*n and med[U]>=1 and q95 is not None and med[U]>q95 and p*2<=.05)
            summary['contrasts'][a]=dict(positive=pos,negative=neg,ties=n-pos-neg,median=float(med[U]),matched_q95=q95,
                    p_two_sided=p,passed=passed,higher_units=int((med>med[U]).sum()))
            summaries['recall_minus_'+a]=med
        summary['arm_medians']={a:float(summaries[a][U]) for a in ARMS}
        np.savez_compressed(OUT/'white-unit-controls.npz',rms=rms,frequency=freq,controls=controls,**summaries)
    else:np.savez_compressed(OUT/'white-unit-controls.npz',rms=rms,frequency=freq,controls=controls)
    summary['gate']=len(summary['contrasts'])==2 and all(c['passed'] for c in summary['contrasts'].values())
    return rows,summary


def compute():
    plan=read(OUT/'protocol.json');spec=plan['analysis']['selection']
    assert digest(plan)==read(OUT/'registration.json')['plan_sha'] and spec['code'][SCRIPT.name]==file_sha(SCRIPT)
    split=read(OUT/'roster.json');assert spec['roster']==file_sha(OUT/'roster.json')
    units=spec['candidates'];idx=units['36'].index(U)
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'));cases=[]
    qs=lines(REPAIRED/'questions.jsonl');outputs=lines(REPAIRED/'case_results.jsonl')
    with threadpool_limits(limits=2):
        repair=repaired_records(qs,outputs,cases,tok,units)
        co=coda_records(qs,outputs,split,units,tok,cases)
        white,ws=white_records(split,tok,cases)
    panels={}
    for name in ('switch','stable_reference','stable_other_colour','other'):
        subset=[r for r in co if r['panel']==name]
        panels[name]=dict(n=len(subset),unique_largest=sum(r['single_largest'] for r in subset),
             median_abs_A=float(np.median([abs(r['delta_A'][idx]) for r in subset])) if subset else None)
        if name=='switch':
            counts=[sum(r['delta_write'][i]>0 for r in subset) for i in range(len(units['36']))]
            panels[name].update(positive_by_unit=dict(zip(units['36'],counts)),gate=len(subset)>=12 and counts[idx]>=.75*len(subset))
    causal={}
    for k in ('b36','b39','learned8','static8'):
        p=[r['arms'][k] for r in repair if r['arms'][k]['available']]
        causal[k]=dict(available=len(p),within_layout=sum(v['within_layout'] for v in p),cross=sum(v['cross'] for v in p),
            actually_flipped_within=sum(v['within_layout'] and v['tokens'][0]!=v['tokens'][1] for v in p),rescues=sum(v['cross_rescue'] for v in p))
    result=dict(coda=panels,white=ws,repair=causal,wrong=len(repair),with_training_attribution=sum(r['attribution'] is not None for r in repair),
            gpu_seconds=0,prospective=False)
    rows=repair+co+white;qmap={q['case_id']:q for q in cases}
    write_questions(OUT/'questions.jsonl',list(qmap.values()));write_questions(OUT/'case_results.jsonl',rows)
    save(OUT/'conclusion.json',result)
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=VIEW.read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    show=dict(rows=rows,questions={k:dict(prompt=q['prompt'],ids=q['input_ids']) for k,q in qmap.items()})
    (OUT/'u6198-3d.html').write_text(template.replace('__DATA__',json.dumps(show,ensure_ascii=False,allow_nan=False).replace('</','<\\/')),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False),flush=True)


def archive():
    assert not read(OUT/'browser-check.json')['errors']
    files={'case_results.jsonl':'case_results','questions.jsonl':'questions','conclusion.json':'results','runtime.log':'log',
        'white-B36-answer.npz':'native_field','white-unit-controls.npz':'reproducibility','protocol.json':'protocol','u6198-3d.html':'derived'}
    for n in ('roster.json','registration.json','centre-search.json','preflight.json','browser-check.json'):
        files[n]='reproducibility'
    for p in (SCRIPT,VIEW,HERE.parent/'gpt5_temp/check_u6198_controls.cjs'):
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p==SCRIPT else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    cli=Client(CENTER,token_file=TOKEN_FILE);center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','复用修正版与全层归档，保留全 B36 单元值、两句式反例、同词及形状对照和技术/预测门结果。')
    readback(center,OUT,RUN,rec);print('Verified',len(rec['artifacts']),flush=True)


if __name__=='__main__':
    checked_dir(OUT,256*2**20,operation='U6198 同词、形状和批布局复核')
    {'search':search,'register':register,'compute':compute,'archive':archive}[sys.argv[1]]()
