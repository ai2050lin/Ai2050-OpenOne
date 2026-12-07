"""Test a one-dimensional account of the output written by the same two MLP units for three hues."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from threadpoolctl import threadpool_limits

import free_alias_b39_gate_value as parent
from c022_bounded_bf16_reader import bf16_range
from green_source_shape_technical import (CENTER, MDL, TOKEN_FILE, Center, Client, assert_closed,
    checked_dir, digest, file_sha, read, readback, save, validate_plan, write_questions)
from white_source_shape_field_preflight import lines


OUT=parent.OUT.parent/'free_alias_shared_colour_pair_v1'
METHOD='free-alias-shared-colour-pair.v1'
RUN='free-alias-shared-colour-pair-v1'
HUES=('pink','red','white')
UNITS=[5556,6914]
RULE=('Exactly B39 units 5556 and 6914 previously assigned to all three labels pink, red, white. Reconstruct their '
      'three native write projections from the weight columns and the BF16 activations for every previously eligible '
      'alias pair, independent of the observed answer. Same physical units across all three axes; each token has its '
      'own weight vector centered across the original eleven. Retain sign and raw magnitude, no row standardization. '
      'Technical gate: per-entry agreement with archived group writes <1e-8 and the same raw activation on all three '
      'axes. Fit a single direction through the origin by SVD on discovery fruit/common-minus-scientific frame 0 '
      'only, freeze, evaluate without adjustment on every held organ/frame. One line is adequate only if each of four '
      'panels contains >=12 independent genera and >=90% squared magnitude of the three-axis write lies on this '
      'line in every panel. Target is this pair only. Check exact two-column reconstruction, sign divergence between '
      'hues, full-layer discrepancy and counterexamples. Multiple frames are repeated measures. No causal, identity-'
      'independent recall, or independent-blind evidence. No new model forward.')


def freeze(cli):
    src=parent.parent(cli,parent.OUT,['protocol.json','questions.jsonl','case_results.jsonl','conclusion.json','controls.json'])
    assert all(v['passed'] for v in read(parent.OUT/'conclusion.json')['technical'].values())
    plan=read(parent.OUT/'protocol.json')
    original=plan['analysis']['selection']
    colors=original['colors'];axes=[colors.index(c) for c in HUES]
    assert all(read(parent.OUT/'controls.json')['groups'][j]==UNITS for j in axes)
    deps={p.name:file_sha(p) for p in [Path(__file__),Path(parent.organ.__file__),parent.prior.HERE/'free_alias_shared_pair.html']}
    decision=dict(rule=RULE,units=UNITS,hues=HUES,axes=axes,all_ids=original['ids'],source=src,dependencies=deps)
    plan.update(title='B39 同一对单元在粉红、红、白三个色词上的写入是否只有一个方向',
                objective=RULE,principle='Native down column and centered final readout multiply each unit change; compare a fixed one-direction approximation on other genera.',
                hypothesis='Across naming and organ changes one fixed scalar controls at least 90 percent of this pair write energy in each panel.',
                alternatives='Two differently directed output columns can be modulated independently; final output can also be determined elsewhere.',
                criteria=RULE,analysis=dict(method_version=METHOD,selection=decision,scoring_sha256=digest(RULE),code_sha256=digest(deps),
                required_artifact_roles=['protocol','questions','case_results','results','log','script','reproducibility']))
    validate_plan(plan)
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0 and not cli.request('/runs?method='+METHOD+'&limit=1')['total']
        pf=cli.preflight(plan)
        assert any(p['run_id']==parent.RUN and 'same_acquisition_key' in p['reasons'] for p in pf['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pf)
        save(OUT/'registration.json',cli.start(pf,RUN,'analysis_only','对已有同株换名原场检验粉红、红、白的共用两单元是否只写入一个方向。',parent.RUN))
    assert digest(read(OUT/'protocol.json'))==digest(plan)
    return decision


def compute(spec):
    axes=spec['axes']
    index=read(MDL/'model.safetensors.index.json')['weight_map']
    name='model.layers.39.mlp.down_proj.weight'
    file=MDL/index[name]
    shape,offset=bf16_range(file,name)
    assert shape[0]==5120 and shape[1]==17408
    down=parent.organ.unpack(np.memmap(file,mode='r',dtype='<u2',shape=shape,offset=offset)[:,UNITS])
    basis=parent.organ.matrix('lm_head.weight',spec['all_ids'])*parent.organ.matrix('model.norm.weight')
    weight=(basis-basis.mean(0))[axes]@down
    source=lines(parent.OUT/'case_results.jsonl')
    questions={q['ids'][0]:q for q in lines(parent.OUT/'questions.jsonl')}
    rows=[];maxerr=0.
    for r in source:
        # Verify that the archived per-label copies refer to the very same raw units.
        values=np.asarray([v['a'] for v in r['unit_values']])[:,axes,:]
        assert np.array_equal(values,np.repeat(values[:,0:1,:],3,axis=1))
        delta=values[1,0]-values[0,0]
        terms=weight*delta
        writes=terms.sum(1)
        err=float(np.max(abs(writes-np.array(r['group'])[axes])))
        maxerr=max(maxerr,err)
        rows.append({k:r[k] for k in ('genus','cohort','part','frame','ids','names','answers','refs','first')}|
                    dict(activations=values[:,0].tolist(),terms=terms.T.tolist(),write=writes.tolist(),full=np.array(r['full'])[axes].tolist()))
    assert maxerr<1e-8
    train=np.array([r['write'] for r in rows if (r['cohort'],r['part'],r['frame'])==('discovery','fruit',0)])
    assert len(train)>=12
    _,_,vh=np.linalg.svd(train,full_matrices=False)
    axis=vh[0]
    if axis[np.argmax(abs(axis))]<0:axis=-axis
    for r in rows:
        v=np.asarray(r['write'])
        approx=(v@axis)*axis
        r.update(rank1=approx.tolist(),squared_error=float(np.sum((approx-v)**2)),squared_signal=float(v@v),
                 opposite=bool(v.min()<0<v.max()))
    panels={}
    for part in ('fruit','flower'):
        for frame in (0,1):
            chosen=[r for r in rows if (r['cohort'],r['part'],r['frame'])==('held',part,frame)]
            energy=sum(r['squared_signal'] for r in chosen)
            recovery=1-sum(r['squared_error'] for r in chosen)/energy if energy else None
            panels[f'{part}/{frame}']=dict(genera=len(chosen),energy_recovery=recovery,opposite=sum(r['opposite'] for r in chosen),
                                           passed=len(chosen)>=12 and recovery is not None and recovery>=.90)
    result=dict(weights_hue_by_unit=weight.tolist(),frozen_line=axis.tolist(),fit_genera=len(train),panels=panels,
                one_direction_passed=all(p['passed'] for p in panels.values()),exact_max_error=maxerr,
                local_col_cosine=float(weight[:,0]@weight[:,1]/(np.linalg.norm(weight[:,0])*np.linalg.norm(weight[:,1]))),
                singular_values=np.linalg.svd(weight,compute_uv=False).tolist(),gpu_seconds=0)
    save(OUT/'conclusion.json',result);write_questions(OUT/'case_results.jsonl',rows)
    write_questions(OUT/'questions.jsonl',[questions[r['ids'][0]] for r in rows])
    lib=parent.prior.HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=(parent.prior.HERE/'free_alias_shared_pair.html').read_text(encoding='utf8')
    payload=dict(rows=rows,prompts={r['ids'][0]:questions[r['ids'][0]]['prompts'] for r in rows})
    (OUT/'replay-3d.html').write_text(template.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8')).replace('__DATA__',json.dumps(payload,ensure_ascii=False).replace('</','<\\/')),encoding='utf8')
    (OUT/'runtime.log').write_text(f'{len(rows)} physical alias pairs. Three-axis reconstruction max error {maxerr}. No GPU.\n',encoding='utf8')


def main(action):
    checked_dir(OUT,64*2**20,operation='两单元跨色词方向核验')
    cli,c=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(c)
    if (OUT/'server-receipt.json').exists():
        readback(c,OUT,RUN,read(OUT/'server-receipt.json'));return
    spec=freeze(cli)
    if action=='compute':
        with threadpool_limits(limits=4):compute(spec)
        return
    assert action=='archive' and read(OUT/'browser-check.json')['errors']==[]
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','conclusion.json':'results',
           'centre-search.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility',
           'runtime.log':'log','browser-check.json':'reproducibility','replay-3d.html':'derived'}
    for p in [Path(__file__),Path(parent.__file__),parent.prior.HERE/'free_alias_shared_pair.html']:
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p.suffix=='.py' else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items()]))
    rec=cli.submit(RUN,OUT/'archive-files.json','completed','三色对应的真实写入、原值、匹配原题、反例及固定一维方向检验。')
    readback(c,OUT,RUN,rec);print('Verified',len(rec['artifacts']),flush=True)


if __name__=='__main__':main(sys.argv[1])
