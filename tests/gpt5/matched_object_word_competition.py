"""Read fixed MLP writes, native block changes and available intervention arms on the same option-free colour errors."""
from collections import Counter,defaultdict
from pathlib import Path
from urllib.parse import urlencode
import json
import shutil
import sys

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer
import matched_colour_first_report as report
from matched_colour_first_report import matched, CENTER, TOKEN_FILE, MDL, Client, Center, assert_closed, checked_dir, read, save, file_sha, digest, readback, validate_plan, write_questions, lines
from c022_bounded_bf16_reader import bf16_range

HERE=matched.HERE
OUT=matched.BASE/'matched_object_word_competition_v1'
METHOD='matched-object-word-competition.v1'
RUN='matched-object-word-competition-v1'
SCRIPT=Path(__file__).resolve()
VIEW=SCRIPT.with_suffix('.html')
BLOCKS=(36,39)
RULE=dict(
    question='On the exact eleven previously opened wrong-colour first-token rows, does the previously selected B36 eight-unit or B39 four-unit write consistently point in the direction the whole native block moved the reference-vs-emitted-token margin? Does changing the wording of the same noun move those writes toward the correct word when its emitted word changes to the human reference?',
    roster='Reuse all 212 original CoDa questions in the original 53 pairs; enumerate every recorded other-basic-colour start. Archive both frames of each affected object, retaining cases where both were wrong or the other frame began outside the palette. Pair by original question input IDs, frame, full prompt, noun, external colour and exact actual first token; no new family. Direct-correct counterpart must actually emit the canonical leading-space reference ID. Contextual mentions after step one do not qualify.',
    observations='Answer-position field only. For token row contrast v=(W_ref-W_wrong)*final_gamma, use v dot (h_out-h_in)/RMS_out as the whole native block change at a fixed scale, and v dot (W_down[:,I] A[I])/RMS_out as the fixed unit group write. Store normalized lens before and after, RMS scaling change and rounding difference. Subtract the group from the whole to retain all other writes and numerical residual. These are direct linear projections, distinct from output changes under ablation. Use the same reference and actual first token weights on both frames. For frame comparisons use raw unscaled dots, avoiding unequal or missing RMS and any normalization inferred from another question.',
    controls='128 deterministic sign/permutation rotations of each actual group vector preserving its full residual L2, seeded 2026120201 per block, shared between cases. These provide an orientation benchmark only. For each same-noun switch, take all other panel objects of the same broad WordNet category and same input token lengths in both frames which emit the exact wrong token in both frames, or the exact reference in both frames (separate strata). Do not relax these keys. Archive intersections including empty ones. Compare the switch signed direct change to matched no-switch changes using identical token rows and orientation. No activation-frequency-matched native random unit field in this study.',
    gate='Retrospective descriptive test only. To nominate a block for a future prospective trial require at least 12 distinct switch nouns, matched controls of BOTH output kinds for at least 80% of switch nouns, and positive change beyond medians of BOTH matched control strata on >=75% of all switch nouns. Within wrong-arm group support report sign agreement with whole block, absolute size, and 95th percentile rotation magnitude (exact denominator); ratios only when abs(whole)>=0.25. Represent signs/ties separately. No correction after seeing cases, no held prediction claim. Existing 64-family / 24-shape material and prior behaviour gates remain independent.',
    causal='Read archived true-model arms only for matching question text/input identity. Admit a block arm only if original alternate-batch full-vocabulary first ID equals original natural first on that very question, eleven grouped logits agree within 0.05, native full-logit physical restore was exact, residual dose >=0.01 and control/edit norm ratio in [0.90,1.10]. Retain every failure. Use 11-group reference-minus-named-rival logit margin separately from single-token output. Show native, edit, control, physical restore actual first tokens; a reference rescue additionally requires control keeps the exact native wrong word. No new intervention, no attribution of the rest of a block specifically to attention or to individual unmeasured neurons.',
    gu='For each switch, partition observed unscaled frame change of the fixed group into symmetric gate and value terms: dSiLU(G)*mean(U), dU*mean(SiLU(G)), and discrepancy from saved native BF16 product difference. Weight each by its own down column and the same reference-rival readout. Sizes are descriptive; they do not isolate causal gate or value effects.',
    resources='CPU reanalysis of registered private bytes only; zero GPU. Independent families, prospective evaluation and installation-level 3D verification are out of this old panel.')


def search():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    result={}
    for k,t in [('method',METHOD),('q','同题'),('q','异色物对'),('q','原生写入'),('q','真实物体'),('q','等幅')]:
        reply=cli.request('/runs?'+urlencode({k:t,'limit':100}))
        result[t]=dict(total=reply['total'],runs=[[a['id'],a['plan']['title']] for a in reply['items']])
    result['parents']={}
    verify=matched.native.branch.old.base.parent
    for folder,names in [(report.OUT,['questions.jsonl','case_results.jsonl','last-position-bf16.npz','layers.json','protocol.json','mention-review.json']),
                         (matched.OUT,['native-values.jsonl','material-freeze.json','projection-coefficients.npz','protocol.json']),
                         (matched.ATLAS,['questions.jsonl','case_results.jsonl','native.npz','conclusion.json','protocol.json','test.py'])]:
        result['parents'][folder.name]=verify(cli,folder,names)
    if not (OUT/'centre-search.json').exists():save(OUT/'centre-search.json',result)
    print({k:v['total'] for k,v in result.items() if 'total' in v},flush=True)


def register():
    proof=read(OUT/'centre-search.json')
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    plan=read(report.OUT/'protocol.json')
    assert plan['acquisition']['model_snapshot']==report.snapshot(MDL)
    assert file_sha(MDL/'tokenizer.json')==plan['acquisition']['tokenizer_sha256']
    for folder in (matched.ATLAS,matched.OUT,report.OUT):
        p=proof['parents'][folder.name]
        assert all(file_sha(folder/n)==v for n,v in p['files'].items())
    code={p.name:file_sha(p) for p in (SCRIPT,VIEW,Path(matched.native.branch.old.base.organ.__file__))}
    spec=dict(rules=RULE,parents=proof['parents'],candidates=read(matched.ATLAS/'protocol.json')['analysis']['selection']['units'],
              gpu_seconds=0,rotations=128,seed=2026120201,code=code)
    plan.update(title='同物换问法后的实际错色首词、两组 MLP 写入和整块变化',
        objective=RULE['question'],principle=RULE['observations'],hypothesis='A fixed MLP group consistently tracks the block change and the change toward the human-reference first word on frame switches.',
        alternatives='Other writes, changing normalization, generic output-word preference, wording and BF16 arithmetic.',
        criteria=RULE['gate']+' '+RULE['causal'],analysis=dict(method_version=METHOD,selection=spec,code_sha256=digest(code),
            scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','log','protocol','script','reproducibility']))
    validate_plan(plan)
    if not (OUT/'registration.json').exists():
        assert proof[METHOD]['total']==0 and cli.request('/runs?method='+METHOD+'&limit=1')['total']==0
        check=cli.preflight(plan)
        parent=proof['parents'][report.OUT.name]['run']
        assert any(m['run_id']==parent and 'same_acquisition_key' in m['reasons'] for m in check['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',check)
        reg=cli.start(check,RUN,'analysis_only','把同一原题的末层竞争、固定单元写入、同物换式和历史等幅干预接在一起，核验可解释范围。',parent)
        assert reg['plan_sha']==digest(plan)
        save(OUT/'registration.json',reg)
    assert digest(plan)==digest(read(OUT/'protocol.json'))


def read_columns(block,ids):
    name=f'model.layers.{block}.mlp.down_proj.weight'
    folder=MDL/read(MDL/'model.safetensors.index.json')['weight_map'][name]
    shape,offset=bf16_range(folder,name)
    bits=np.memmap(folder,dtype='<u2',mode='r',shape=shape,offset=offset)
    return matched.native.branch.old.base.organ.unpack(bits[:,ids])


def causal(row,wrong,ref,hues,block,arms):
    c=row['causal']
    if not c:return dict(available=False,reason=row['missing'])
    i=arms.index(f'b{block}');j=arms.index(f'b{block}_control');phys=arms.index('physical_restore')
    scores=np.asarray(c['scores']);ed,dose=c['doses'][f'b{block}']
    rot=dose/ed if ed else None
    gap=float(np.max(np.abs(scores[0]-row['scores'])))
    raw=[int(c['top'][idx]) for idx in [0,i,j,phys]]
    margins=(scores[:,hues[0]]-scores[:,hues[1]])[[0,i,j,phys]].tolist()
    tests=dict(top_matches=raw[0]==row['top'],score_match=gap<=.05,restore=bool(c['restored'] and raw[0]==raw[-1]),
               dose=bool(ed>=.01 and rot is not None and .9<=rot<=1.1))
    return dict(available=True,tests=tests,admitted=all(tests.values()),top_ids=raw,margins=margins,
                edit_dose=ed,control_dose=dose,max_drift=gap,margin_control_minus_edit=margins[2]-margins[1],
                rescued=bool(all(tests.values()) and raw[0]==wrong and raw[1]==ref and raw[2]==wrong))


def compute():
    with threadpool_limits(limits=2):
        analyze()


def analyze():
    src=read(OUT/'protocol.json')['analysis']['selection']
    assert len(read(OUT/'registration.json')['plan_sha'])==64
    questions=lines(report.OUT/'questions.jsonl')
    raw={r['id']:r for r in lines(matched.OUT/'native-values.jsonl')}
    qby={r['case_id']:r for r in questions}
    allrows={r['case_id']:r for r in lines(matched.ATLAS/'case_results.jsonl')}
    atlas_questions={r['case_id']:r for r in lines(matched.ATLAS/'questions.jsonl')}
    arm_names=read(matched.ATLAS/'conclusion.json')['arms']
    panel_items=read(matched.OUT/'material-freeze.json')['items']
    objects={cid:it for it in panel_items for cid in it['ids'] if cid in qby}
    lens=read(report.OUT/'layers.json')
    wrongcases=[r for r in questions if report.colour(r['word']) not in (None,r['reference'])]
    assert set(lens)=={q['case_id'] for q in wrongcases}
    weights={b:read_columns(b,src['candidates'][str(b)]) for b in BLOCKS}
    epsilon=read(MDL/'config.json')['rms_norm_eps'];matrix=matched.native.branch.old.base.organ.matrix
    gamma=matrix('model.norm.weight')
    bits=np.load(report.OUT/'last-position-bf16.npz',allow_pickle=False)
    fields=dict(zip(bits['ids'].tolist(),matched.native.branch.old.base.organ.unpack(bits['fields']),strict=True));bits.close()
    rotations={}
    for b in BLOCKS:
        rng=np.random.default_rng(src['seed']+b)
        rotations[b]=[(rng.permutation(len(gamma)),rng.choice([-1,1],len(gamma))) for _ in range(src['rotations'])]
    families={objects[cid]['key']:objects[cid] for cid in qby}
    question_export={};rows=[]
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'))
    def export(cid):
        q=qby[cid]
        assert q['prompt']==allrows[cid]['input']==atlas_questions[cid]['prompt']==raw[cid]['prompt']
        assert q['input_ids']==atlas_questions[cid]['input_ids'] and tok.decode([q['first']])==q['word']
        assert q['first']==allrows[cid]['top']==raw[cid]['top']
        question_export[cid]=q|dict(native=raw[cid]['native'],span=atlas_questions[cid]['span'])
    for q in wrongcases:
        cid=q['case_id'];it=objects[cid];frame=q['frame'];other=it['ids'][1-frame];p=qby[other]
        assert it['ids'][frame]==cid and p['reference']==q['reference']
        comp=lens[cid];ref=comp['reference_id'];wrong=q['first']
        assert ref==tok.encode(' '+q['reference'],add_special_tokens=False).ids[0] and comp['rival_id']==wrong
        rival=report.colour(q['word']);hues=[matched.COLORS.index(v) for v in (q['reference'],rival)]
        axis=np.diff(matrix('lm_head.weight',[wrong,ref]),axis=0)[0]*gamma
        h=fields[cid];rms=np.sqrt(np.mean(h**2,axis=1)+epsilon)
        switch=p['first']==ref
        expected_lengths=[len(qby[c]['input_ids']) for c in it['ids']]
        controls={'reference':[],'rival':[]}
        if switch:
            for key,alt in sorted(families.items()):
                if alt['key']==it['key'] or alt['category']!=it['category']:continue
                if [len(qby[c]['input_ids']) for c in alt['ids']]!=expected_lengths:continue
                starts=[qby[c]['first'] for c in alt['ids']]
                for name,tok_id in [('reference',ref),('rival',wrong)]:
                    if starts==[tok_id,tok_id]:controls[name].append(alt['ids'])
        for c in [cid,other]+[x for group in controls.values() for pair in group for x in pair]:export(c)
        row=dict(case_id=cid,counterpart=other,noun=q['noun'],frame=frame,reference=q['reference'],rival=rival,
            ref_id=ref,wrong_id=wrong,switch=switch,other_first=p['word'],wrong_prompt=q['prompt'],other_prompt=p['prompt'],
            counterpart_layer_available=other in fields,control_ids=controls,blocks={})
        for b in BLOCKS:
            key=f'b{b}'
            units=src['candidates'][str(b)]
            gua=lambda c:np.asarray(raw[c]['native'][key],dtype=float)
            coef=axis@weights[b]
            def write(c):return float(coef@gua(c)[:,2])
            actual=gua(cid);counter=gua(other)
            group=weights[b]@actual[:,2]
            before=h[b];after=h[b+1]
            group_raw=float(axis@group)
            whole=float(axis@(after-before)/rms[b+1])
            direct=group_raw/rms[b+1];unassigned=whole-direct
            scale=float(axis@before*(1/rms[b+1]-1/rms[b]))
            lens_step=float(np.subtract(*comp['values'][b+1])-np.subtract(*comp['values'][b]))
            rounding=lens_step-whole-scale
            rotation_values=np.array([axis@(group[perm]*sign)/rms[b+1] for perm,sign in rotations[b]])
            norms=[np.linalg.norm(group[perm]*sign) for perm,sign in rotations[b]]
            assert np.allclose(norms,np.linalg.norm(group),rtol=1e-12)
            normalized_range=float(np.quantile(np.abs(rotation_values),.95))
            ds=float(write(other)-group_raw)
            a0,a1=actual[:,0]*expit(actual[:,0]),counter[:,0]*expit(counter[:,0])
            gate=(a1-a0)*(actual[:,1]+counter[:,1])/2
            value=(counter[:,1]-actual[:,1])*(a0+a1)/2
            rounding_unit=counter[:,2]-actual[:,2]-gate-value
            weighted=[float(coef@v) for v in (gate,value,rounding_unit)]
            assert abs(ds-sum(weighted))<1e-7
            controls_delta={k:[write(pair[1-frame])-write(pair[frame]) for pair in ps] for k,ps in controls.items()}
            if tok.encode(' '+rival,add_special_tokens=False).ids==[wrong]:
                proj=raw[cid]['projections'][key]
                assert np.isclose(group_raw,proj[hues[0]]-proj[hues[1]],rtol=1e-7,atol=1e-7)
            row['blocks'][key]=dict(units=units,write_norm=float(np.linalg.norm(group)),direct=direct,whole=whole,remaining=unassigned,
                scale_change=scale,rounding=rounding,lens_change=lens_step,lens_before=float(np.subtract(*comp['values'][b])),
                lens_after=float(np.subtract(*comp['values'][b+1])),raw_write=group_raw,other_raw_write=write(other),frame_delta=ds,
                reference_minus_wrong_coefficients=coef.tolist(),switch_gate_value_rounding=weighted,matched_delta=controls_delta,
                rotation_q95=normalized_range,rotations=rotation_values.tolist(),aligned_sign=int(np.sign(whole)*np.sign(direct)),
                fraction=direct/whole if abs(whole)>=.25 else None,
                causal=causal(allrows[cid],wrong,ref,hues,b,arm_names),counterpart_causal=causal(allrows[other],wrong,ref,hues,b,arm_names),
                other_whole=float(axis@(fields[other][b+1]-fields[other][b])/np.sqrt(np.mean(fields[other][b+1]**2)+epsilon)) if other in fields else None)
        rows.append(row)
    summarize(rows,question_export)


def summarize(rows,questions):
    switches=[r for r in rows if r['switch']]
    assert len({r['noun'] for r in switches})==len(switches)
    both=[r for r in switches if all(r['control_ids'].values())]
    report_summary=dict(wrong_rows=len(rows),unique_nouns=len({r['noun'] for r in rows}),switches=len(switches),
        controls_reference=sum(bool(r['control_ids']['reference']) for r in switches),
        controls_rival=sum(bool(r['control_ids']['rival']) for r in switches),both_controls=len(both),
        switch_other_full_field=sum(r['counterpart_layer_available'] for r in switches),blocks={},gpu_seconds=0)
    for key in ['b36','b39']:
        pieces=[r['blocks'][key] for r in rows]
        obs=[r['blocks'][key] for r in switches]
        better=sum(all(r['blocks'][key]['frame_delta']>np.median(v) for v in r['blocks'][key]['matched_delta'].values())
                   and r['blocks'][key]['frame_delta']>0 for r in both)
        causal_values=[p['causal'] for p in pieces if p['causal']['available']]
        with_ratios=[p['fraction'] for p in pieces if p['fraction'] is not None]
        review=dict(aligned=sum(p['aligned_sign']>0 for p in pieces),opposite=sum(p['aligned_sign']<0 for p in pieces),
            zero=sum(p['aligned_sign']==0 for p in pieces),rotation_exceeded=int(sum(abs(p['direct'])>p['rotation_q95'] for p in pieces)),
            ratio_n=len(with_ratios),median_abs_fraction=float(np.median(np.abs(with_ratios))) if with_ratios else None,
            switches_positive=sum(p['frame_delta']>0 for p in obs),matched_better=better,
            gate=bool(len(switches)>=12 and len(both)>=.8*len(switches) and better>=.75*len(switches)),
            history_available=len(causal_values),history_admitted=sum(c['admitted'] for c in causal_values),
            history_rescued=sum(c['rescued'] for c in causal_values),direct_amounts=[p['direct'] for p in pieces],
            switch_gate_larger=sum(abs(p['switch_gate_value_rounding'][0])>abs(p['switch_gate_value_rounding'][1]) for p in obs),
            negative_crossings=[r['case_id'] for r in rows if r['blocks'][key]['lens_before']>=0 and r['blocks'][key]['lens_after']<0])
        report_summary['blocks'][key]=review
    save(OUT/'conclusion.json',report_summary)
    write_questions(OUT/'questions.jsonl',list(questions.values()));write_questions(OUT/'case_results.jsonl',rows)
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=VIEW.read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    data=dict(rows=rows,questions=questions)
    (OUT/'word-competition-3d.html').write_text(template.replace('__DATA__',json.dumps(data,ensure_ascii=False,allow_nan=False).replace('</','<\\/')),encoding='utf8')
    (OUT/'run.log').write_text(f'{len(rows)} wrong-colour prompts, {len(switches)} direct same-object switches. All 128 rotations matched norms. CPU archived-byte analysis, no new forward or interventions. Initial serialization of rotation_exceeded (numpy.int64) failed; converted that count to a built-in int. Compare frozen-analysis.py with the archived executable. No threshold or data change.\n',encoding='utf8')
    print(report_summary,flush=True)


def archive():
    assert read(OUT/'browser-check.json')['errors']==[]
    files={'run.log':'log','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results',
           'word-competition-3d.html':'derived','browser-check.json':'reproducibility','centre-search.json':'reproducibility',
           'protocol.json':'protocol','registration.json':'reproducibility','preflight.json':'reproducibility'}
    assert file_sha(OUT/'frozen-analysis.py')==read(OUT/'protocol.json')['analysis']['selection']['code'][SCRIPT.name]
    files['frozen-analysis.py']='reproducibility'
    for path in [SCRIPT,VIEW,HERE.parent/'gpt5_temp/check_object_word_competition.cjs']:
        shutil.copyfile(path,OUT/path.name);files[path.name]='script' if path==SCRIPT else 'reproducibility'
    manifest=OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    cli=Client(CENTER,token_file=TOKEN_FILE);center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,manifest,'completed','旧题错色条件、同物换式、原生单元投影和已存干预的逐题对照，明确未过门及缺项。')
    readback(center,OUT,RUN,receipt)
    print('Read back',len(receipt['artifacts']),receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    checked_dir(OUT,128*2**20,operation='无选项物体错色竞争复算')
    {'search':search,'register':register,'compute':compute,'archive':archive}[sys.argv[1]]()
