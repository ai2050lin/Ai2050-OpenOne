"""Reconstruct historical physical layouts for exact duplicates in the open colour atlas."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlencode

import numpy as np
import unaided_colour_identity_controls as identity
from unaided_colour_identity_controls import (HERE, REPO, ATLAS, checked_dir, CENTER,TOKEN_FILE,Center,Client,
    assert_closed,parent_receipt, read,save,digest,file_sha,readback,validate_plan,write_questions)

PARENT=identity.OUT
FIXED=ATLAS.parent/'run-a14e8pwn'
OUT=PARENT.parent/'unaided_colour_batch_layout_v1'
SCRIPT=Path(__file__).resolve()
VIEW=SCRIPT.with_suffix('.html')
QA=HERE.parent/'gpt5_temp/check_unaided_layout.cjs'
METHOD='unaided-colour-batch-layout.v1'
RUN='unaided-colour-batch-layout-v1'
RULE={
    'question':'Does the reconstructed physical batch layout separate exactly reproducible from nonidentical observations when the full input is identical? Are the five first-ID reversals seen within one layout or only across different layouts?',
    'roster':'Exactly 330 open parent literal matches; no alias or reserve examples. Retain both source copies, both wordings, singleton and truncated final batches. Reconstruct from original hashed line order with original contiguous 32, dynamic max sequence width and left padding. Record batch index, row, row count, width, left pad, physical noun and answer columns, valid prefix and actual logical RoPE positions. Verify source questions, result native indices and ordered tensor IDs. Replicate old 330 paired results before interpreting differences.',
    'success':'For each pair record bitwise equality for B26/H36 pre-O, B36 eight and B39 four G/U/A plus all eleven grouped scores and actual unrestricted first token. Contrast joint exactness with equality of (batch size, padded width). Tabulate all four outcomes including counterexamples, identical vs different row slot, swapped first ID, full-vocabulary first colour/formatter, max difference at each measured readout. Report descriptive fractions only. Disjoint known 165 names reused, no new held-out prediction. Shapes with different width and size can co-vary. Do not infer causality from historic order.',
    'additional':'Check archived B26/H36 native attention probabilities on aligned unpadded input positions and summed object span; these are an extra diagnostic separate from old joint agreement. Check every exact prompt+token match in existing same-snapshot 12x64 native-recovery archive for first and scores and shared native G/U/A, retaining missing cases. Compare original CoDa and VG separately to this third measurement. No substitution of the external references, no weights or outputs from absent conditions.',
    'next':'If all five switches coincide with layout change and same-layout joint agreement is complete, nominate padding as a technical hypothesis. Require an independently fixed controlled same-input replay changing width alone for causal attribution to geometry. Otherwise nominate surviving equal-shape exceptions for joint row-slot/batch tests. Outside scope: original mechanism gates and confirmations/lockboxes. CPU only.'}


def client():
    return Client(CENTER,token_file=TOKEN_FILE)


def search():
    cli=client();assert_closed(Center(CENTER,TOKEN_FILE))
    matches={}
    for k,v in [('method',METHOD),('q','批形'),('q','固定形状'),('q','无档案同名'),('q','几何复现')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    src={}
    for folder,files in [(ATLAS,('protocol.json','test.py','questions.jsonl','case_results.jsonl','native.npz')),
                         (PARENT,('protocol.json','case_results.jsonl','questions.jsonl','native.jsonl','conclusion.json')),
                         (FIXED,('protocol.json','test.py','questions.jsonl','case_results.jsonl','training-attribution.npz','validation.npz','test.npz'))]:
        src[folder.name]=parent_receipt(cli,folder,files)
    assert all(s['status']=='current_center_verified' for s in src.values())
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,sources=src))
    print('Verified similar runs and three original private receipts.',flush=True)


def lines(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(s) for s in stream if s.strip()]


def register():
    cli=client();assert_closed(Center(CENTER,TOKEN_FILE))
    proof=read(OUT/'centre-search.json')
    assert not (OUT/'registration.json').exists() and proof['matches'][METHOD]['total']==0
    assert cli.request('/runs?method='+METHOD+'&limit=1')['total']==0
    plan=read(ATLAS/'protocol.json');fx=read(FIXED/'protocol.json')
    for key in ('model_snapshot','tokenizer_sha256','model_id'):
        assert plan['acquisition'][key]==fx['acquisition'][key]
    cases=[f['ids'] for q in lines(PARENT/'case_results.jsonl') for f in q['frames']]
    assert len(cases)==330 and len({c for pair in cases for c in pair})==660
    stage=dict(rules=RULE,parents=proof['sources'],roster_digest=digest(cases),budget_gpu_seconds=0,
               code={p.name:file_sha(p) for p in (SCRIPT,VIEW,QA)})
    plan.update(title='同一物名两份原场的左填充、注意力与选词稳定性',
        objective=RULE['question'],hypothesis='The native shape defined by batch size and physical width separates historical disagreements.',
        principle=RULE['roster'],alternatives='Row slot, compute order, CPU/GPU kernels, residual precision and shape-dependent readout may differ.',
        criteria=RULE['success']+' '+RULE['next'],analysis=dict(method_version=METHOD,selection=stage,scoring_sha256=digest(RULE),
            code_sha256=digest(stage['code']),required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']))
    validate_plan(plan);pre=cli.preflight(plan)
    origin=proof['sources'][ATLAS.name]['run_id']
    assert any(x['run_id']==origin and 'same_acquisition_key' in x['reasons'] for x in pre['matches'])
    save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pre)
    reg=cli.start(pre,RUN,'analysis_only','按旧题单原始顺序重建批形，逐题比对原先的两份数值和已有第三份固定布局实测。',origin)
    assert reg['plan_sha']==digest(plan);save(OUT/'registration.json',reg)
    print('Registered 330 pairs for CPU-only replay.',flush=True)


def load_layout():
    q=lines(ATLAS/'questions.jsonl')
    assert read(ATLAS/'protocol.json')['acquisition']['generation']['batch']==32
    with np.load(ATLAS/'native.npz',allow_pickle=False) as z:
        assert z['case_ids'].tolist()==[r['case_id'] for r in q]
    records=lines(ATLAS/'case_results.jsonl')
    assert [r['case_id'] for r in q]==[r['case_id'] for r in records]
    layouts={}
    for offset in range(0,len(q),32):
        batch=q[offset:offset+32];width=max(len(r['input_ids']) for r in batch)
        for lane,r in enumerate(batch):
            n=len(r['input_ids']);pad=width-n
            assert records[offset+lane]['native_row']==offset+lane and len(records[offset+lane]['attention'])==n
            layouts[r['case_id']]=dict(batch=offset//32,row=lane,size=len(batch),width=width,length=n,
                left_pad=pad,physical_noun=[pad+i for i in r['span']],answer_column=width-1,answer_logical=n-1)
    return layouts,{r['case_id']:r for r in q},{r['case_id']:r for r in records}


def fixed_rows():
    from collections import defaultdict
    questions={r['case_id']:r for r in lines(FIXED/'questions.jsonl')}
    outcomes={r['case_id']:r for r in lines(FIXED/'case_results.jsonl')}
    by_input=defaultdict(list)
    for path in ('training-attribution.npz','validation.npz','test.npz'):
        with np.load(FIXED/path,allow_pickle=False) as z:
            va,vb=z['gua36'],z['gua39']
            for j,cid in enumerate(z['ids'].tolist()):
                q=questions[cid];r=outcomes[cid]
                assert r['input']==q['prompt'] and r['frame']==q['frame']
                by_input[q['prompt'],tuple(q['input_ids'])].append(dict(case_id=cid,split=q['split'],
                    top=r['top'][0],word=r['output'],scores=r['scores'][0],gua36=va[j].tolist(),gua39=vb[j].tolist()))
    return by_input


def maxdiff(a,b):
    return float(np.max(np.abs(np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64))))


def same_bits(a,b):
    x=np.asarray(a,dtype=np.float32);y=np.asarray(b,dtype=np.float32)
    assert x.shape==y.shape and np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    return bool(np.array_equal(x.view(np.uint32),y.view(np.uint32)))


def compute():
    spec=read(OUT/'protocol.json')['analysis']['selection']
    assert digest(read(OUT/'protocol.json'))==read(OUT/'registration.json')['plan_sha']
    assert all(file_sha(p)==spec['code'][p.name] for p in (SCRIPT,VIEW,QA))
    pairs=lines(PARENT/'case_results.jsonl')
    assert digest([f['ids'] for q in pairs for f in q['frames']])==spec['roster_digest']
    layouts,questions,original=load_layout()
    raw={r['case_id']:r for r in lines(PARENT/'native.jsonl')};fixed=fixed_rows()
    with np.load(ATLAS/'native.npz',allow_pickle=False) as z:
        for k in ('head128','gua36','gua39'):
            values=z[k]
            assert all(same_bits(r[k],values[original[c]['native_row']]) for c,r in raw.items())
    assert all(r['scores']==original[c]['scores'] and r['top']==original[c]['top'] for c,r in raw.items())
    cfg=read(ATLAS/'protocol.json')['analysis']['selection']
    fx_cfg=read(FIXED/'protocol.json')['analysis']['selection']
    assert cfg['units']==fx_cfg['units']
    results=[];used={};duplicates={}
    for p in pairs:
        for f in p['frames']:
            ids=f['ids'];left,right=[questions[c] for c in ids]
            assert left['input_ids']==right['input_ids'] and left['prompt']==right['prompt'] and left['span']==right['span']
            obs=[raw[c] for c in ids];la,lb=[layouts[c] for c in ids]
            relation=('equal' if la['width']==lb['width'] else 'unequal')+'_width_'+('equal' if la['size']==lb['size'] else 'unequal')+'_size'
            fields={k:same_bits(obs[0][k],obs[1][k]) for k in ('head128','gua36','gua39')}
            assert fields==f['identical_by_field'] and all(maxdiff(obs[0][k],obs[1][k])==f['max_abs_delta'][k] for k in fields)
            exact=all(fields.values()) and f['score_groups_identical'] and f['first_id_identical']
            assert f['score_groups_identical']==(obs[0]['scores']==obs[1]['scores']) and f['first_id_identical']==(obs[0]['top']==obs[1]['top'])
            attention=[]
            for c,o in zip(ids,obs):
                att=original[c]['attention'];mass=original[c]['object_mass']
                assert abs(sum(att[j] for j in left['span'])-mass)<2e-6
                used[c]=o|dict(attention=att,object_mass=mass)
                attention.append(att)
            additional=fixed.get((left['prompt'],tuple(left['input_ids'])),[])
            comparison=[]
            for third in additional:
                duplicates[third['case_id']]=third
                comparison.append(dict(case_id=third['case_id'],top=third['top'],word=third['word'],
                    same_first=[r['top']==third['top'] for r in obs],
                    delta=[{k:maxdiff(r[k],third[k]) for k in ('scores','gua36','gua39')} for r in obs]))
            results.append(dict(case_id=ids[0],noun=p['noun'],frame=f['frame'],refs=p['refs'],ids=ids,layout=[la,lb],
                relation=relation,equal_shape=relation=='equal_width_equal_size',equal_slot=la['row']==lb['row'],
                native_equal=fields,joint_exact=exact,first_equal=f['first_id_identical'],score_equal=f['score_groups_identical'],
                raw_max=f['max_abs_delta'],score_max=f['max_score_delta'],attention_equal=same_bits(*attention),
                attention_max=maxdiff(*attention),mass_delta=abs(used[ids[0]]['object_mass']-used[ids[1]]['object_mass']),
                first_ids=[r['top'] for r in obs],words=[r['word'] for r in obs],fixed=comparison))
    assert sum(r['joint_exact'] for r in results)==122 and sum(not r['first_equal'] for r in results)==5
    def summary(rs):
        return dict(n=len(rs),raw_joint=sum(r['joint_exact'] for r in rs),first_flip=sum(not r['first_equal'] for r in rs),
            head_equal=sum(r['native_equal']['head128'] for r in rs),attention_equal=sum(r['attention_equal'] for r in rs),
            attention_max=max((r['attention_max'] for r in rs),default=None),
            score_max=max((r['score_max'] for r in rs),default=None),mass_max=max((r['mass_delta'] for r in rs),default=None),
            raw_max={k:max((r['raw_max'][k] for r in rs),default=None) for k in ('head128','gua36','gua39')})
    bins={k:summary([r for r in results if r['relation']==k]) for k in sorted({r['relation'] for r in results})}
    slots={f'{s}/{v}':summary([r for r in results if r['equal_shape']==s and r['equal_slot']==v]) for s in (True,False) for v in (True,False)}
    still=[r['case_id'] for r in results if r['joint_exact']!=r['equal_shape']]
    third=[(r,c) for r in results for c in r['fixed']]
    fixed_summary=dict(matched=len({r['case_id'] for r,c in third}),measurements=len(third),same_first_coda=sum(c['same_first'][0] for r,c in third),
        same_first_photo=sum(c['same_first'][1] for r,c in third),missing=len([r for r in results if not r['fixed']]),
        switch_rechecked=[dict(noun=r['noun'],frame=r['frame'],observed=r['words'],third=c['word'],comparisons=c['delta']) for r,c in third if not r['first_equal']])
    outcome=dict(by_shape=bins,by_slot=slots,all=summary(results),third=fixed_summary,shape_prediction_exceptions=still,
        old_reproduced=True,total_batches=len({v['batch'] for v in layouts.values()}),switches=[r for r in results if not r['first_equal']],
        GPU_seconds=0,causal_interpretation=False)
    save(OUT/'conclusion.json',outcome);write_questions(OUT/'case_results.jsonl',results)
    write_questions(OUT/'questions.jsonl',[questions[c] for c in used]);write_questions(OUT/'native.jsonl',list(used.values()))
    save(OUT/'fixed-layout.json',duplicates)
    lib=REPO/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=VIEW.read_text(encoding='utf-8').replace('/*LIB*/',lib.read_text(encoding='utf-8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf-8'))
    display=dict(records=results,raw=used,fixed=duplicates,units=cfg['units'],inputs={c:questions[c]['prompt'] for c in used})
    (OUT/'layout-3d.html').write_text(template.replace('__DATA__',json.dumps(display,ensure_ascii=False,allow_nan=False).replace('</','<\\/')),encoding='utf-8')
    print('Verified',len(results),'identical-input comparisons back to the original arrays; shape prediction exceptions:',len(still),flush=True)


def archive():
    assert read(OUT/'browser-check.json')['verified']
    files={'questions.jsonl':'questions','protocol.json':'protocol','case_results.jsonl':'case_results','conclusion.json':'results','native.jsonl':'native_field',
           'fixed-layout.json':'native_field','layout-3d.html':'derived','runtime.log':'log'}
    for n in ('centre-search.json','preflight.json','registration.json','browser-check.json'):
        files[n]='reproducibility'
    for p in (SCRIPT,VIEW,QA):
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p==SCRIPT else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in files.items()]))
    center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else client().submit(RUN,OUT/'archive-files.json','completed',
        '原生重复输入的批宽、物理位置、真实值、五个翻转与可得固定形状第三份测量。')
    readback(center,OUT,RUN,receipt)
    print('Verified private archive objects:',len(receipt['artifacts']),flush=True)


if __name__=='__main__':
    checked_dir(OUT,128*2**20,operation='同一原题历史批形复核')
    {'search':search,'register':register,'compute':compute,'archive':archive}[sys.argv[1]]()
