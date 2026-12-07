"""Can a same-token recall/copy contrast forecast the size of the final white preference for an object?"""
from collections import defaultdict
import json
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

import white_attribute_position_forecast as prior
import white_b38_colour_writers as writer
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,
                                         file_sha,read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

HERE=Path(__file__).resolve().parent
OUT=HERE/'result/white_same_word_source_onset_v1'
RUN='white-same-word-source-onset-v1'
METHOD='white-same-word-source-onset.v1'
LAYERS=(0,1,2,4,8,12,16,24,32,38,39)
SITES=('name','attribute','answer')
ARMS=('recall','copy','shape','foil')
MODELS=('mean','lexical','source','shape','foil')
RULE=('Previously opened one-model BF16 original panel, 384 prompts, no GPU. Use same 16/32 family split as '
      'B38 writer study; only frame 0 of discovery families fits each predictor; evaluate both frames separately '
      'on 32 disjoint families. Require both recall and copy natural completions to be exactly white with same '
      'first token for primary statistics; still report excluded questions. For each fixed residual boundary '
      'hs[0,1,2,4,8,12,16,24,32,38,39] at last noun token, actual attribute and last input token use '
      'L2-normalized native state. Verify identical four-arm noun token prefixes and residual bits, equal actual '
      'token IDs/offsets for recall and copy at each site, and copy/foil differs in exactly one input token. '
      'For source-order decoding use projection on the discovery mean of paired recall-minus-copy normalized '
      'states at the same boundary and site. An eligible held pair is correct if the projection difference '
      'is positive (>1e-8), ties abstain and count as incorrect. Pass at >=.80 of all eligible pairs and '
      'one-sided paired sign p*66<=.05 in both frames. Also record projections of shape and foil and whether '
      'the literal instruction/colour cue is visible by the site (full-text source baseline). This decodes '
      'a prompt condition; here source wording and explicit card color are confounded. '
      'The separate family-specific quantitative target is the actual archived FINAL white-vs-gray palette logit '
      'margin for recall minus that for white copy. It is a within-output preference change, not accuracy. '
      'Only prefix features at or before k are allowed. Kernel ridge .25 I, centered feature blocks each '
      'having unit mean squared norm on fit and combined by unweighted sum. Baselines: discovery target mean, two-block lexical model '
      '(mean of native input embeddings across actual noun tokens, character/token/position geometry), latter '
      'augmented with same-site recall-minus-shape, or copy-minus-foil. Main is lexical plus same-site '
      'recall-minus-copy. Compare also to the same main predictor applied to another held family (cyclic sort '
      'by family ID within the same frame, exact noun token count and positions; omit singleton strata from '
      'that comparison). All predictions use training-frame intercept; no recentering on held labels. '
      'Each site/boundary gate requires >=12 eligible paired families for each comparator, '
      '>=10% lower mean absolute error and paired one-sided sign p*330<=.05 for all five comparators in '
      'both frames. Fixed grid: earliest passed boundary is the earliest sampled only. Publish full curves, '
      'failures, match coverage, both arms and target identity, original prompts and token offsets in 3D. '
      'Both data sets were exposed in earlier research; no claim of a blind, causal or white-specific circuit.')


def load(rows, wanted,log):
    """Keep the predeclared boundaries for only the requested split. Preserve native bit patterns."""
    index={q['case_id']:q for q in rows if q['family_id'] in wanted}
    staged=defaultdict(list)
    for entry in read(writer.white.OUT/'case_results.json'):
        case=entry['case_id']
        if case not in index:continue
        path=writer.white.OUT/entry['artifact'] if 'artifact' in entry else writer.pilot.OUT/entry['parent_native_values']['name']
        staged[path].append((entry['artifact_row'],case))
    packed={}
    start=monotonic()
    for i,(path,items) in enumerate(staged.items(),1):
        with np.load(path,allow_pickle=False) as source:
            ids=source['ids'].tolist()
            bits=source['residual']
            if path.parent==writer.pilot.OUT:
                with np.load(prior.raw.STABLE/'native-attribution-v2.npz',allow_pickle=False) as stable:
                    assert stable['ids'].tolist()==ids
                    objectives=stable['objectives']
            else:objectives=source['objectives']
            for j,case in items:
                assert ids[j]==case and bits.shape[1:]==(41,3,5120)
                packed[case]=(bits[j,list(LAYERS)],float(objectives[j,1]))
        dt=monotonic()-start
        if i%6==0 or i==len(staged):log(f'分片 {i}/{len(staged)}，已用 {dt:.1f}s，预计剩余 {dt*(len(staged)-i)/i:.1f}s')
    assert set(packed)==set(index)
    return packed


def sample(rows,packed,embedding,tokenizer):
    parts=defaultdict(dict)
    for q in rows:
        if q['case_id'] in packed:parts[q['family_id'],q['frame']][q['arm']]=q
    meta=[];states=[];y=[];lex=[];geometry=[]
    for (family,frame),arm in sorted(parts.items()):
        q=arm['recall']
        data=[packed[arm[n]['case_id']] for n in ARMS]
        rr,cc=arm['recall'],arm['copy']
        for name,(bits,_) in zip(ARMS,data):
            other=arm[name]
            assert other['input_ids'][:other['token_sites'][0]+1]==q['input_ids'][:q['token_sites'][0]+1]
            assert np.array_equal(bits[:,0],data[0][0][:,0])
        assert rr['token_sites']==cc['token_sites']
        assert all(rr['input_ids'][j]==cc['input_ids'][j] for j in rr['token_sites'])
        ct=cc['input_ids']; ft=arm['foil']['input_ids']
        assert len(ct)==len(ft) and sum(a!=b for a,b in zip(ct,ft))==1
        first=next(j for j,(a,b) in enumerate(zip(rr['input_ids'],ct)) if a!=b)
        cue_words=[tokenizer.decode([ids[first]]).strip().casefold() for ids in (rr['input_ids'],ct)]
        assert cue_words==['pending','white']
        noun_tokens=[q['input_ids'][j] for j in q['noun_span']]
        lex.append(np.mean([embedding[t] for t in noun_tokens],axis=0))
        geometry.append([len(q['noun']),len(noun_tokens),*q['token_sites']])
        v=np.stack([((b.astype(np.uint32)<<16).view(np.float32)) for b,_ in data])
        v/=np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-20)
        states.append(v)
        margins=[z for _,z in data]
        y.append(margins[0]-margins[1])
        eligible=(rr['archived_output'].strip().casefold()==cc['archived_output'].strip().casefold()=='white'
                  and rr['original_first']==cc['original_first'])
        meta.append(dict(family=family,frame=frame,noun=q['noun'],eligible=eligible,first_difference=first,cue_words=cue_words,delta_lengths=[len(t['input_ids']) for t in (rr,cc)],
                         noun_tokens=len(noun_tokens),positions=q['token_sites'],token_ids=[q['input_ids'][j] for j in q['token_sites']],
                         ids=[arm[n]['case_id'] for n in ARMS],answers=[arm[n]['archived_output'] for n in ARMS],margins=margins,
                         first_tokens=[arm[n]['original_first'] for n in ARMS],prompts=[arm[n]['prompt'] for n in ARMS],
                         cue_visible=[first<=j for j in q['token_sites']]))
    return meta,np.stack(states),np.array(y),np.stack(lex),np.array(geometry,dtype='d')


def kernel(train,test):
    centre=train.mean(0)
    a=train.astype('d')-centre
    b=test.astype('d')-centre
    scale=(a*a).sum(1).mean()
    if scale<1e-14: return np.zeros((len(a),len(a))),np.zeros((len(b),len(a)))
    return a@a.T/scale,b@a.T/scale


def predict(blocks,y):
    tr=np.sum([a for a,b in blocks],axis=0)
    te=np.sum([b for a,b in blocks],axis=0)
    return y.mean()+te@np.linalg.solve(tr+.25*np.eye(len(y)),y-y.mean())


def judge(error,base):
    if not len(error):return dict(n=0,passed=False,reason='no matched other family')
    v=writer.paired(error,base,330)
    v['passed']=bool(len(error)>=12 and v['passed'])
    return v


def run(qs,split,log):
    from tokenizers import Tokenizer
    local=writer.sparse.late.parent.organ.parent.layers.local
    tokenizer=Tokenizer.from_file(str(writer.sparse.late.parent.organ.parent.MDL/'tokenizer.json'))
    tokens=sorted({q['input_ids'][j] for q in qs for j in q['noun_span']})
    embed=dict(zip(tokens,local.matrix('model.embed_tokens.weight',tokens)))
    fitfields=load(qs,set(split['fit']),log)
    fitmeta,x,y,l,g=sample([q for q in qs if q['frame']==0],fitfields,embed,tokenizer)
    keep=[i for i,m in enumerate(fitmeta) if m['eligible']]
    assert len(keep)>=8
    x,y,l,g=x[keep],y[keep],l[keep],g[keep]
    directions=(x[:,0]-x[:,1]).astype('d').mean(0)
    directions/=np.maximum(np.linalg.norm(directions,axis=-1,keepdims=True),1e-20)
    del fitfields
    frozen=OUT/'fit-directions.npz'
    if frozen.exists():
        with np.load(frozen,allow_pickle=False) as old:
            assert np.array_equal(directions,old['axis']) and np.array_equal(y,old['target'])
    else:np.savez_compressed(frozen,axis=directions,target=y,families=[fitmeta[i]['family'] for i in keep])
    save(OUT/'fit-freeze.json',dict(sha256=file_sha(frozen),fit_ids=[fitmeta[i]['ids'] for i in keep],scoring=file_sha(Path(__file__)),
                                     ridge=.25,boundaries=LAYERS,split=split))
    log('训练方向与预算已冻结，开始读取另一批家族的状态。')
    heldfields=load(qs,set(split['test']),log)
    meta,z,truth,tl,tg=sample(qs,heldfields,embed,tokenizer)
    del heldfields
    assert len(meta)==64 and len(set(m['family'] for m in meta))==32
    base=[kernel(l,tl),kernel(g,tg)]
    static=predict(base,y)
    for m,v in zip(meta,truth):m.update(target=float(v),layers={})
    maps={}
    for frame in (0,1):
        clusters=defaultdict(list)
        for i,m in enumerate(meta):
            if m['eligible'] and m['frame']==frame:clusters[m['noun_tokens'],*m['positions']].append(i)
        maps[frame]={i:group[(n+1)%len(group)] for group in clusters.values() if len(group)>1 for n,i in enumerate(group)}
    reports={}
    for li,boundary in enumerate(LAYERS):
        for si,site in enumerate(SITES):
            key=f'{boundary}/{site}'
            rz=z[:,:,li,si]
            tx=x[:,:,li,si]
            projections=rz@directions[li,si]
            predictions={'mean':np.full(len(z),y.mean()),'lexical':static}
            for name,(a,b) in [('source',(0,1)),('shape',(0,2)),('foil',(1,3))]:
                predictions[name]=predict(base+[kernel(tx[:,a]-tx[:,b],rz[:,a]-rz[:,b])],y)
            for i,m in enumerate(meta):
                m['layers'][key]=dict(source_scores=projections[i].tolist(),predictions={k:float(v[i]) for k,v in predictions.items()})
            frames={}
            for frame in (0,1):
                idx=np.array([i for i,m in enumerate(meta) if m['frame']==frame and m['eligible']])
                diff=projections[idx,0]-projections[idx,1]
                nz=abs(diff)>1e-8
                wins=int(sum(diff>1e-8));nn=int(nz.sum())
                p=min(1.,66*binomtest(wins,nn,.5,alternative='greater').pvalue) if nn else 1.
                e=abs(predictions['source']-truth)
                controls={k:judge(e[idx],abs(v[idx]-truth[idx])) for k,v in predictions.items() if k!='source'}
                ix=np.array(list(maps[frame]),dtype=int)
                jx=np.array(list(maps[frame].values()),dtype=int)
                controls['other_family']=judge(e[ix],abs(predictions['source'][jx]-truth[ix]))
                frames[str(frame)]=dict(n=len(idx),correct=wins,ties=len(idx)-nn,p=p,detection=bool(len(idx)>=12 and wins/len(idx)>=.8 and p<=.05),
                    mean_projection_difference=float(diff.mean()),forecast=all(v['passed'] for v in controls.values()),comparisons=controls)
            reports[key]=frames
    for i,m in enumerate(meta):m['matched_other_family']=meta[maps[m['frame']][i]]['family'] if i in maps[m['frame']] else None
    write_questions(OUT/'case_results.jsonl',meta)
    gates={s:{task:[k for k in LAYERS if all(reports[f'{k}/{s}'][str(fr)][task] for fr in (0,1))]
                    for task in ('detection','forecast')} for s in SITES}
    save(OUT/'conclusion.json',dict(gates=gates,results=reports,train_eligible=len(keep),held_pairs=len(meta),eligible=sum(m['eligible'] for m in meta),
        held_genera_or_families=32,layers=LAYERS,feature_time='only h at k and noun-prefix inputs',gpu_seconds=0))
    template=(HERE/'white_source_onset.html').read_text(encoding='utf8')
    lib=HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    payload=json.dumps(dict(rows=meta,boundaries=LAYERS,sites=SITES,arms=ARMS),separators=(',',':'))
    page=template.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    (OUT/'source-3d.html').write_text(page.replace('__DATA__',payload.replace('</','<\\/')),encoding='utf8')


def main():
    checked_dir(OUT,96*2**20,operation='同一白色首词的来源读出与真正分差预测')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    if (OUT/'server-receipt.json').exists():
        readback(center,OUT,RUN,read(OUT/'server-receipt.json'));return
    assert read(OUT/'centre-search.json')[METHOD]['total']==0
    proof=writer.inputs(cli)
    proof['pilot_objectives']=writer.VERIFY(cli,prior.raw.STABLE,'qwen14-white-source-shape-field-calibration-v2',['native-attribution-v2.npz'])
    proof['previous']=writer.VERIFY(cli,writer.OUT,writer.RUN,['writer-freeze.json','protocol.json','case_results.jsonl'])
    proof['earlier_position']=writer.VERIFY(cli,prior.OUT,prior.RUN,['protocol.json','conclusion.json'])
    split=read(writer.OUT/'protocol.json')['analysis']['selection']['split']
    paths=[Path(__file__),HERE/'white_source_onset.html',Path(writer.__file__)]
    deps={p.name:file_sha(p) for p in paths}
    spec=dict(rule=RULE,parents=proof,split=split,code=deps,boundaries=LAYERS)
    if not (OUT/'registration.json').exists():
        plan=read(writer.white.OUT/'protocol.json')
        plan.update(title='同物同白词时来源从哪一层可读、能否预测最终颜色偏好差',objective=RULE,criteria=RULE,
           principle='Separate classifying the visible source condition from forecasting the magnitude of its effect for a new object.',
           hypothesis='A cross-frame residual source contrast may explain family-specific changes in final white preference.',
           alternatives='Reading source instructions only, word shape, generic attribute request, direct white/gray card, register or family prior.',
           analysis=dict(method_version=METHOD,selection=spec,code_sha256=digest(deps),scoring_sha256=digest(spec),
                         required_artifact_roles=['questions','case_results','protocol','results','script','log','reproducibility']))
        validate_plan(plan);pf=cli.preflight(plan)
        assert any(x['run_id']==writer.white.RUN and 'same_acquisition_key' in x['reasons'] for x in pf['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pf)
        save(OUT/'registration.json',cli.start(pf,RUN,'analysis_only','区别辨认提示来源与预测新物体实际白灰分差，控制同词和错配。',writer.white.RUN))
    assert digest(read(OUT/'protocol.json')['analysis']['selection'])==digest(spec)
    shutil.copyfile(writer.white.OUT/'questions.jsonl',OUT/'questions.jsonl')
    status='completed'
    with (OUT/'runtime.log').open('a',encoding='utf8') as stream:
        def log(line):print(line,file=stream,flush=True);print(line,flush=True)
        try:
            log('开始读回冻结发现家族的已采原场。')
            with threadpool_limits(limits=3):run(lines(OUT/'questions.jsonl'),split,log)
        except Exception as exc:
            import traceback
            log(traceback.format_exc());status='failed';save(OUT/'conclusion.json',dict(status=status,error=repr(exc)))
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','protocol.json':'protocol','conclusion.json':'results','runtime.log':'log',
           'fit-directions.npz':'reproducibility','fit-freeze.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility',
           'centre-search.json':'reproducibility','source-3d.html':'derived'}
    for p in paths:
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p.suffix=='.py' else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in files.items() if (OUT/n).is_file()]))
    rec=cli.submit(RUN,OUT/'archive-files.json',status,'完整保存双任务预测、逐题对照和未过门条件。')
    readback(center,OUT,RUN,rec);print(status,rec['receipt_sha256'],flush=True)
    if status!='completed':raise RuntimeError(read(OUT/'conclusion.json'))


if __name__=='__main__':main()
