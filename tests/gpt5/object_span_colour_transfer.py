"""Test an answer-blind object-name to attention-write to colour readout on open Qwen3-14B fields."""
from collections import Counter
from pathlib import Path
import json
import shutil
from time import monotonic

import numpy as np
from scipy.stats import binomtest

from green_source_shape_technical import (CENTER, TOKEN_FILE, MDL, Center, Client, assert_closed, checked_dir,
    digest, file_sha, parent_receipt, read, readback, save, snapshot, validate_plan)
from white_source_shape_field_preflight import lines
from real_object_color_material import COLORS
from colour_recall_conditional_communities import OUT as OLD, COLORS as SIX
from color_word_embedding_geometry import shard_path, weight_rows
import within_class_colour as taxonomy_source


BASE=OLD.parent
OUT=BASE/'object_span_colour_transfer_v2'
HEAD=BASE/'routine-work/run-7tfvu44i'
MLP=BASE/'routine-work/run-a14e8pwn'
ATLAS=BASE/'routine-work/run-8gjenu06'
SCRIPT=Path(__file__).resolve()
RUN='qwen14-object-span-eleven-colour-transfer-v2'
METHOD='qwen14-object-span-eleven-colour-transfer.v2'
SEED=371101
RULES={
    'scope':'Only the open CoDa Single training materials. Use the archived six-colour fitted/held noun partitions of the six fixed B39 groups. Fit frame 0; assess held nouns in both frames. All eleven output colours compete. Record actual unrestricted first token, external typical colour and eleven-colour model winner separately.',
    'readout':'Each input head provides 11 fixed colour-direction projections of its native final-query attention-weighted write from only the noun span. No evaluation answer, label, logit, gradient, winner, or B39 field enters any prediction. The head signals do require a contextual forward. Target is the native vector of eleven alias-group logits centred across colours within prompt.',
    'fit':'Independently rank 1560 heads by squared scalar correlation across fit nouns and 11 columns after column centering. Keep eight highest from distinct blocks, deterministic native index tiebreak. Fit scalar coefficients per head pooled across all 11 colours, column means form intercept, z-normalize each head by one global training RMS, ridge penalty 1 on mean squared loss times sample size (solve standardized X.T X + I).',
    'baselines':'Training mean output; mean output of three nearest train names by boundary-padded character trigram Jaccard with noun tie-break; direct name-embedding ridge to the 11 logits; 128 distinct sets of eight random heads from identical blocks, excluding fitted heads, fit the same scalar readout. Same fit data and frame.',
    'success':'In each frame require at least 10% lower mean per-noun centred-logit MAE than each mean, spelling, direct embedding, paired sign p<=.05/6 for each, and smaller mean MAE than at least 122 of 128 same-block controls. Output the winner accuracy and the matched full first-token hit separately. Other endpoints descriptive.',
    'groups':'Six B39 targets are signed group sums divided by total absolute A*d(external colour margin)/dA, with old immutable membership. Fit a ridge map from the eight selected contextual writes to these six shares; compare in both frames with global train mean and oracle external-colour-conditional train means. Labels define measured shares, not predictor inputs. This tests association, not mediation.',
    'name_only':'Mean the BF16 input embeddings of all actual name-span tokens. Center on fit, unit-normalize each example, linear kernel ridge regularization 1. Predict selected head writes then apply frozen readout. Compare direct embedding to logits, char trigrams, and mean. No evaluation contextual state for these three name-based predictors.',
    'scale':'Apply frozen name-only methods to public VG atlas entries without explicit colour words. Exclude any noun in all 115 CoDa names, ambiguous normalized VG names (multiple synsets); require both frames and unique case IDs. Count stronger separation using nonoverlap with all training noun terminal words, and disjoint WordNet first-sense self/immediate @ hypernyms from actual VG synset self/immediate @ hypernyms, skipping unknowns; secondary approximation only. Report both cohorts, per-colour counts, model target and photo mode separately. No full-vocabulary reconstruction claim.',
}


def log(s):
    print(s,flush=True)
    with (OUT/'runtime.log').open('a',encoding='utf-8') as stream:
        print(s,file=stream)


def prepare(client):
    if client.request('/runs?method='+METHOD+'&limit=2')['total']:
        raise ValueError('Exact analysis already registered')
    proof={}
    for tag,folder,files in [
        ('head',HEAD,('protocol.json','training-head-writes.npz','questions.jsonl','frozen-candidates.json')),
        ('mlp',MLP,('protocol.json','training-attribution.npz','questions.jsonl','case_results.jsonl')),
        ('atlas',ATLAS,('protocol.json','questions.jsonl','case_results.jsonl')),
        ('groups',OLD,('historical-family-split-and-groups.json','protocol.json'))]:
        proof[tag]=parent_receipt(client,folder,files)
        if proof[tag]['status']!='current_center_verified':
            raise ValueError('Missing verified parent '+tag)
    plan=read(HEAD/'protocol.json')
    snap=plan['acquisition']['model_snapshot']
    tokenizer=plan['acquisition']['tokenizer_sha256']
    if snap!=snapshot(MDL) or tokenizer!=file_sha(MDL/'tokenizer.json'):
        raise ValueError('Local snapshot differs')
    for path in (MLP,ATLAS):
        acq=read(path/'protocol.json')['acquisition']
        if (snap,tokenizer)!=(acq['model_snapshot'],acq['tokenizer_sha256']):
            raise ValueError('Mismatched source version')
    wn=taxonomy_source.OUT/'wordnet.zip'
    if file_sha(wn)!=taxonomy_source.WN_SHA:
        raise ValueError('WordNet version differs')
    q=[r for r in lines(HEAD/'questions.jsonl') if r['source']=='CoDa' and r['split']=='train' and r['group']=='Single' and not r['lexical']]
    photo=[r for r in lines(ATLAS/'questions.jsonl') if r['source']=='VG' and r['split']=='photo' and not r['lexical']]
    if len(q)!=230 or not photo:
        raise ValueError('Unexpected source scope')
    with (OUT/'questions.jsonl').open('w',encoding='utf-8') as stream:
        for r in q+photo:
            print(json.dumps(r,ensure_ascii=False),file=stream)
    qsha=file_sha(OUT/'questions.jsonl')
    design=dict(rules=RULES,parents=proof,seed=SEED,wordnet_sha=taxonomy_source.WN_SHA,
                embedding_tensor='model.embed_tokens.weight',embedding_shard_sha256=file_sha(shard_path()))
    plan.update(title='无答案提示的物名写入预测十一色输出和末层颜色组',objective='检验从物名到实际色词选择和末层归因的可预测性，另审计跨资料规模。',
                principle=RULES['readout'],criteria=RULES['success'],hypothesis='A small set of native noun-reading heads predicts colour preferences in held noun families.',
                alternatives='General lexical similarity, output priors, nonselective heads, semantic family overlap and dispersed paths.')
    plan['dataset']=dict(id='open-coda-head-writes-and-vg-name-transfer',revision='v1',case_count=len(q)+len(photo),
        content_sha256=qsha,questions_file_sha256=qsha,split_manifest_sha256=digest([r['case_id'] for r in q+photo]),
        exposure='Previously open, separated for this analysis. No protected confirmation material.')
    plan['analysis']=dict(method_version=METHOD,code_sha256=file_sha(SCRIPT),scoring_sha256=digest(design),selection=design,
                          required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility'])
    validate_plan(plan)
    check=client.preflight(plan)
    source=proof['head']['run_id']
    if not any(r['run_id']==source and 'same_acquisition_key' in r['reasons'] for r in check['matches']):
        raise ValueError('Missing source acquisition')
    save(OUT/'preflight.json',check)
    save(OUT/'protocol.json',plan)
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    reg=client.start(check,RUN,'analysis_only','按同一无提示词输入拼接物名来源写入、末层归因与原生词表，开放跨资料物名回测。',source)
    if reg['plan_sha']!=digest(plan):
        raise ValueError('Unexpected registration')
    save(OUT/'registration.json',reg)


def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def head_fit(x,y,chosen):
    features=x[:,chosen]
    mean=features.mean(0)
    centered=features-mean
    scale=np.sqrt(np.mean(centered**2,axis=(0,2))).clip(1e-12)
    matrix=(centered/scale[None,:,None]).transpose(0,2,1).reshape(-1,len(chosen))
    weights=np.linalg.solve(matrix.T@matrix+np.eye(len(chosen)),matrix.T@(y-y.mean(0)).ravel())/scale
    return mean,weights


def head_predict(features,fit,ymean):
    center,weights=fit
    return ymean+np.einsum('nhc,h->nc',features-center,weights)


def kernel(fit_x,test_x,fit_y):
    center=fit_x.mean(0)
    a=normalize(fit_x-center)
    b=normalize(test_x-center)
    return fit_y.mean(0)+(b@a.T)@np.linalg.solve(a@a.T+np.eye(len(a)),fit_y-fit_y.mean(0))


def trigrams(name):
    padded='^'+name+'$'
    return {padded[j:j+3] for j in range(max(1,len(padded)-2))}


def spelling(fit_names,y,names):
    lookup=[trigrams(n) for n in fit_names]
    rows=[]
    for name in names:
        g=trigrams(name)
        order=sorted(range(len(lookup)),key=lambda k:(-len(g&lookup[k])/len(g|lookup[k]),fit_names[k]))
        rows.append(y[order[:3]].mean(0))
    return np.stack(rows)


def centered_scores(row,vector=False):
    v=np.asarray(row['scores'] if vector else row['scores'][0],dtype=np.float64)
    if v.shape!=(11,) or not np.isfinite(v).all():
        raise ValueError('Invalid scores')
    return v-v.mean()


def avg_embedding(rows,table):
    return np.stack([np.mean([table[r['input_ids'][i]] for i in r['span']],axis=0) for r in rows])


def compare(err,other):
    delta=other-err
    n=int(np.count_nonzero(delta))
    wins=int((delta>0).sum())
    p=min(1.,6*binomtest(wins,n,.5,alternative='greater').pvalue) if n else 1.
    return dict(wins=wins,adjusted_p=p,passed=bool(err.mean()<=.9*other.mean() and p<=.05))


def evaluate(rows,y,outputs,reference,methods,choices,tag,records):
    winner=y.argmax(1)
    truth=np.array([COLORS.index(c) for c in reference])
    by_method={}
    for method,z in methods.items():
        preds=z.argmax(1)
        exact=np.array([token in choices[k] for token,k in zip(outputs,preds)])
        by_method[method]=dict(mae=float(np.abs(z-y).mean()),pool_hits=int((preds==winner).sum()),
                              unrestricted_hits=int(exact.sum()),reference_hits=int((preds==truth).sum()))
    for i,r in enumerate(rows):
        records.append(dict(panel=tag,case_id=r['case_id'],noun=r['noun'],frame=r['frame'],reference=reference[i],
            actual_first_token=outputs[i],actual_colours=y[i].tolist(),predictions={k:v[i].tolist() for k,v in methods.items()}))
    return dict(n=len(y),methods=by_method,model_reference_hits=int((winner==truth).sum()),
                colours=dict(Counter(reference)),native_colour_tokens=sum(any(t in v for v in choices) for t in outputs),
                native_reference_first_hits=sum(t in choices[k] for t,k in zip(outputs,truth)))


def analyse():
    start=monotonic()
    q=lines(OUT/'questions.jsonl')
    cad={r['case_id']:r for r in q if r['source']=='CoDa'}
    atlas=[r for r in q if r['source']=='VG']
    mlpq={r['case_id']:r for r in lines(MLP/'questions.jsonl') if r['case_id'] in cad}
    results={r['case_id']:r for r in lines(MLP/'case_results.jsonl') if r['case_id'] in cad}
    frozen=read(OLD/'historical-family-split-and-groups.json')
    with np.load(HEAD/'training-head-writes.npz',allow_pickle=False) as z:
        ids=z['ids'].tolist()
        x=z['span_writes'].astype(np.float64).reshape(len(ids),1560,11)
    with np.load(MLP/'training-attribution.npz',allow_pickle=False) as z:
        if z['ids'].tolist()!=ids:
            raise ValueError('Source order differs')
        grad=z['scores'].astype('d')
    if len(ids)!=230 or set(ids)!=set(cad) or not np.isfinite(x).all() or not np.isfinite(grad).all():
        raise ValueError('Unexpected fields')
    rows=[cad[k] for k in ids]
    for k in ids:
        if (cad[k]['input_ids']!=mlpq[k]['input_ids'] or cad[k]['span']!=mlpq[k]['span'] or
                results[k]['input']!=cad[k]['prompt'] or not cad[k]['span']):
            raise ValueError('Noun or prompt differs')
    mplan=read(HEAD/'protocol.json')['analysis']['selection']
    aplan=read(ATLAS/'protocol.json')['analysis']['selection']
    choices=mplan['choices']
    # The head archive's "colors" field lists earlier intervention arms. Its
    # projection columns follow the eleven "choices" in atlas order.
    if aplan['colors']!=COLORS or len(choices)!=11 or aplan['choices']!=choices:
        raise ValueError('Colour vocabulary mismatch')
    y=np.stack([centered_scores(results[k]) for k in ids])
    den=np.abs(grad).sum(1)
    if np.any(den<=0):
        raise ValueError('Empty objective')
    shares=np.stack([grad[:,frozen['candidates'][c]].sum(1)/den for c in SIX],axis=1)
    names=[r['noun'].strip().casefold() for r in rows]
    ref=[r['expected'] for r in rows]
    fit_names={s for c in SIX for s in frozen['splits'][c]['fit']}
    held_names={s for c in SIX for s in frozen['splits'][c]['holdout']}
    if fit_names&held_names or (len(fit_names),len(held_names))!=(51,48):
        raise ValueError('Unexpected open split')
    tr=np.asarray([i for i,r in enumerate(rows) if names[i] in fit_names and r['frame']==0])
    fit_n=[names[i] for i in tr]
    if len(set(fit_n))!=51:
        raise ValueError('Missing fit nouns')
    xt,yt=x[tr],y[tr]
    yc=yt-yt.mean(0)
    xc=xt-xt.mean(0)
    cor=np.einsum('nhc,nc->h',xc,yc)**2/np.einsum('nhc,nhc->h',xc,xc).clip(1e-30)
    selected=[]
    for k in np.argsort(-cor,kind='stable'):
        if int(k)//40 not in {h//40 for h in selected}:
            selected.append(int(k))
        if len(selected)==8:
            break
    fit=head_fit(xt,yt,selected)
    rng=np.random.default_rng(SEED)
    control_sets=[]
    while len(control_sets)<128:
        pick=[h//40*40+int(rng.choice([j for j in range(40) if j!=h%40])) for h in selected]
        if pick not in control_sets:
            control_sets.append(pick)
    sh=xt[:,selected].reshape(len(tr),-1)
    by_colour={c:shares[[i for i in tr if ref[i]==c]].mean(0) for c in SIX}
    locked=dict(heads=[dict(block=h//40,head=h%40,gain=float(a)) for h,a in zip(selected,fit[1])],
                center_per_head=fit[0].tolist(),output_center=yt.mean(0).tolist(),fitting_names=fit_n,
                training_case_ids=[ids[i] for i in tr],controls=control_sets,colour_groups=frozen['candidates'])
    save(OUT/'frozen-readout.json',locked)
    log('Frozen eight heads and 128 matched controls before scoring held material.')
    token_ids=sorted({r['input_ids'][j] for r in q for j in r['span']})
    bits=weight_rows(shard_path(),token_ids)
    table=dict(zip(token_ids,(bits.astype(np.uint32)<<16).view(np.float32)))
    et=avg_embedding([rows[i] for i in tr],table).astype('d')
    def name_models(qs):
        e=avg_embedding(qs,table).astype('d')
        est=kernel(et,e,sh).reshape(len(e),8,11)
        return dict(via_name_and_heads=head_predict(est,fit,yt.mean(0)),embedding=kernel(et,e,yt),
                    spelling=spelling(fit_n,yt,[r['noun'].strip().casefold() for r in qs]),
                    mean=np.tile(yt.mean(0),(len(e),1)))
    records=[]
    summary={}
    for frame in (0,1):
        ev=np.array([i for i,r in enumerate(rows) if names[i] in held_names and r['frame']==frame])
        qs=[rows[i] for i in ev]
        if len(ev)!=48:
            raise ValueError('Missing evaluation observations')
        methods=name_models(qs)
        actual=x[ev][:,selected]
        methods['native_heads']=head_predict(actual,fit,yt.mean(0))
        tag='CoDa-'+str(frame)
        result=evaluate(qs,y[ev],[results[ids[i]]['top'][0] for i in ev],[ref[i] for i in ev],methods,choices,tag,records)
        err=np.abs(methods['native_heads']-y[ev]).mean(1)
        comp={k:compare(err,np.abs(methods[k]-y[ev]).mean(1)) for k in ('spelling','mean','embedding')}
        control_err=[float(np.abs(head_predict(x[ev][:,cs],head_fit(xt,yt,cs),yt.mean(0))-y[ev]).mean()) for cs in control_sets]
        beaten=int(np.count_nonzero(np.asarray(control_err)>err.mean()))
        gs=kernel(sh,actual.reshape(len(ev),-1),shares[tr])
        oracle=np.stack([by_colour[ref[i]] for i in ev])
        gm={'heads':gs,'reference_oracle':oracle,'mean':np.tile(shares[tr].mean(0),(len(ev),1))}
        for j,(i,row) in enumerate(zip(ev,records[-len(ev):])):
            row['measured_group_shares']=shares[i].tolist()
            row['predicted_group_shares']={k:v[j].tolist() for k,v in gm.items()}
        result.update(comparisons=comp,random_controls_beaten=beaten,random_mae_range=[min(control_err),max(control_err)],
                      passed=all(c['passed'] for c in comp.values()) and beaten>=122,
                      group_share_mae={k:np.abs(v-shares[ev]).mean(0).tolist() for k,v in gm.items()})
        summary[tag]=result
    log('Scored 96 held CoDa prompts; evaluating name-only generalization on external open names.')
    ar={r['case_id']:r for r in lines(ATLAS/'case_results.jsonl') if r.get('source')=='VG'}
    ix,syn,_,_=taxonomy_source.taxonomy()
    def family_keys(off):
        return set([off,*syn[off][1]]) if off in syn else set()
    train_keys=set().union(*(family_keys(ix.get(n.replace(' ','_')+'.n.01')) for n in fit_n))
    train_tails={taxonomy_source.normalized(n).split()[-1] for n in fit_n}
    all_names={taxonomy_source.normalized(n) for n in names}
    senses={}
    for r in atlas:
        senses.setdefault(taxonomy_source.normalized(r['noun']),set()).add(r['id'])
    vg=[r for r in atlas if (n:=taxonomy_source.normalized(r['noun'])) not in all_names and len(senses[n])==1]
    strict_ids={r['id'] for r in vg if taxonomy_source.normalized(r['noun']).split()[-1] not in train_tails
                and (keys:=family_keys(ix.get(r['id']))) and not keys&train_keys}
    for frame in (0,1):
        qs=[r for r in vg if r['frame']==frame]
        if len({r['id'] for r in qs})!=len(qs) or len(qs)*2!=len(vg):
            raise ValueError('VG identities are not paired')
        ms=name_models(qs)
        truth=np.stack([centered_scores(ar[r['case_id']],True) for r in qs])
        for r in qs:
            if ar[r['case_id']]['input']!=r['prompt']:
                raise ValueError('Cross-source question mismatch')
        for label,index in [('VG',np.arange(len(qs))),('VG-stricter',np.array([i for i,r in enumerate(qs) if r['id'] in strict_ids]))]:
            tag=label+'-'+str(frame)
            subset=[qs[i] for i in index]
            if not subset:
                raise ValueError('Empty external evaluation')
            summary[tag]=evaluate(subset,truth[index],[ar[r['case_id']]['top'] for r in subset],[r['expected'] for r in subset],
                                  {k:v[index] for k,v in ms.items()},choices,tag,records if label=='VG' else [])
            if label=='VG':
                for row,r in zip(records[-len(qs):],qs):
                    row['in_stricter_cohort']=r['id'] in strict_ids
    with (OUT/'case_results.jsonl').open('w',encoding='utf-8') as stream:
        for r in records:
            print(json.dumps(r,ensure_ascii=False),file=stream)
    save(OUT/'conclusion.json',dict(panels=summary,heads=locked['heads'],colours=COLORS,group_columns=SIX,
         gate=all(summary[f'CoDa-{i}']['passed'] for i in (0,1)),vg_distinct=len(vg)//2,vg_stricter=len(strict_ids),
         fit=51,coda_held=48,full_vg_writes_available=False,new_gpu_seconds=0,open_reanalysis=True))
    log(f'Completed {len(records)} stored evaluations in {monotonic()-start:.1f}s.')


def main():
    checked_dir(OUT,256*2**20,operation='物名来源写入与颜色选择检验')
    client,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        prepare(client)
    if not (OUT/'conclusion.json').exists():
        analyse()
    roles={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results',
           'frozen-readout.json':'reproducibility','protocol.json':'protocol','preflight.json':'reproducibility',
           'centre-search.json':'reproducibility','registration.json':'reproducibility','runtime.log':'log',SCRIPT.name:'script'}
    manifest=OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='core') for n,r in roles.items()]))
    path=OUT/'server-receipt.json'
    receipt=read(path) if path.exists() else client.submit(RUN,manifest,'completed','开放物名来源写入预测、梯度组对应与跨材料词名预测。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print('Verified',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
