"""Predict within-plant fruit-minus-flower colour changes and test paired B39 co-attribution."""
from collections import Counter
from pathlib import Path
import random
import shutil
import sys
from time import monotonic

import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from c022_bounded_bf16_reader import bf16_range
from colour_card_cross_layer_intervention import HERE, write_jsonl
from colour_recall_conditional_communities import select, trade
from green_source_shape_technical import (CENTER,TOKEN_FILE,MDL,Center,Client,assert_closed,checked_dir,digest,
    file_sha,read,readback,save,snapshot,validate_plan)
from real_object_color_material import COLORS
from white_source_shape_field_preflight import lines

OUT=HERE/'result/plant_organ_colour_communities_v1'
SRC=HERE/'result/routine-work/run-30n_y8il'
SCRIPT=HERE/'plant_organ_colour_communities.py'
METHOD='qwen14-paired-organ-b39-contribution-communities.v1'
SEED=371401
RULES=dict(scope='Only the 352 original colour probes (44 disjoint genera, both names, both frames, each flower and fruit). Identity questions excluded from analysis. All answers, including errors and non-colours. 22 discovery common name/frame 0 contrasts fit and freeze. Evaluate 22 historically opened but genus-disjoint others under all four wording/name combinations. No model forward, no new independent lockbox.',
    target='Fruit minus flower within exact same taxon, mode and frame. Native target: difference of archived centered eleven log-sum-exp scores from original BF16 full forward. Hold external reference sets and original unrestricted answers out of predictors. Baseline is train mean shift. Upstream predictor: decode archived B39 postattention residual with exact gamma and lm_head alias weights at final position, calibrate one fixed train mean offset per colour. Do not use final residual or test labels in any prediction.',
    events='For each pair subtract discovery mean fruit-minus-flower A vector. Multiply by derivative of centered single-colour grouped score through final RMSNorm and Wdown, evaluated at midpoint of the two postattention residuals. Take twelve largest magnitudes per colour, stable native ID tiebreak. Reflects identity-dependent modulation about the training organ prior. Keep signe​d estimates separately for frozen candidates. Local linear attribution, not total causal effect.',
    graph='For each of eleven colours apply archival select: require >=3 joint species and excess >=0.5 over marginal product on training events. Weighted Louvain and incident pairs compete on mean edge excess, one group of 2..8 per colour or none. In each held panel count within-group pairs among top twelve. Null: fixed 12 per genus and all marginal unit counts; curveball burn-in 20*n, 1999 draws separated by 2*n trades. Require >=3 observed pairs and corrected p=44*(1+>=observed)/2000 <=.05 for each of the four panels. Panels reuse taxa. Equal row sizes; verify null preserves margins.',
    prediction='MAE of full 11-vector per genus. For each condition predict with pre-MLP alone, adding the trained small community per output colour, or top 32 units per colour by mean discovery absolute centered modulation. In added-unit predictors evaluate physical Wdown columns times archived A in a continuous local readout. Debias each predictor with discovery mean residual only. Compare pre-MLP vs mean, and top32 vs pre-MLP, with >=10% smaller MAE and one-sided paired sign p*8 <=.05 on every test panel. Group incremental prediction descriptive. 64 random sets of 32 from the same layer, keeping pair association and calibration, as specificity control. Report cross-organ choice change relative to source truth as descriptive only.',
    calibration='Float64 local grouped scores from archived final y vs archived BF16 original centered scores must differ <=0.51 on every row and have >=98% matching within-eleven winner. Compare analytic midpoint derivative to two-sided finite difference along a real Wdown column for every fitted pair and all colours, max absolute error <=1e-5. Full network effects or first-divergence layers are not identifiable here.')


def launch():
    checked_dir(OUT,512*2**20,operation='花果部位原生场复用')
    client=Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(Center(CENTER,TOKEN_FILE))
    parent=read(OUT/'parent/server-receipt.json')
    old=read(SRC/'protocol.json')
    source=old['acquisition']
    live=client.request('/runs/'+parent['run_id']+'/receipt?verify=true')
    if live['receipt_sha256']!=parent['receipt_sha256'] or live['archive_state']!='server_verified':
        raise ValueError('Current parent does not verify')
    used=('questions.jsonl','case_results.jsonl','discovery-B39.npz','held-B39.npz','protocol.json')
    ids={i['name']:i['sha256'] for i in live['artifacts'] if i['name'] in used}
    if set(ids)!=set(used) or any(file_sha(SRC/n)!=h for n,h in ids.items()):
        raise ValueError('Parent inputs differ')
    if snapshot(MDL)!=source['model_snapshot'] or file_sha(MDL/'tokenizer.json')!=source['tokenizer_sha256']:
        raise ValueError('Wrong native weights')
    if client.request('/runs?method='+METHOD+'&limit=1')['total']:
        raise ValueError('This analysis is already registered')
    deps={p.name:file_sha(p) for p in [SCRIPT,HERE/'colour_recall_conditional_communities.py',
        HERE/'colour_community_graph.py',HERE/'c022_bounded_bf16_reader.py']}
    policy=dict(rules=RULES,seed=SEED,files=ids,parent=parent['receipt_sha256'],dependencies=deps,
        colours=COLORS,palette=old['analysis']['selection']['choices'])
    plan=old|dict(title='同一植物切换花果后十一色分差与末层原生共归因组',
        objective=RULES['target'],hypothesis='Native B39 inputs predict identity-conditioned shifts; a small selected group may add a repeatable colour-specific increment.',
        principle=RULES['events'],criteria=RULES['prediction']+' '+RULES['graph'],alternatives='Organ-wide prior, generic late writing, abundant units, name form, fruit label outside/inside ambiguity.',
        analysis=dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest(policy),selection=policy,
            required_artifact_roles=['questions','case_results','results','reproducibility','log']))
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    check=client.preflight(plan)
    save(OUT/'preflight.json',check)
    rid=METHOD.replace('.v1','-v1')
    reg=client.start(check,rid,'analysis_only','同一已补档原场的花果留属预测及单元共归因，无新前向。',parent['run_id'])
    save(OUT/'registration.json',reg)
    shutil.copyfile(SRC/'questions.jsonl',OUT/'questions.jsonl')
    shutil.copyfile(SCRIPT,OUT/SCRIPT.name)
    try:
        with threadpool_limits(limits=4):
            compute()
        status='completed'
    except Exception as exc:
        status='failed'
        log('Failed: '+repr(exc))
        save(OUT/'conclusion.json',dict(terminal=status,reason=repr(exc)))
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results',
        'groups.json':'reproducibility','protocol.json':'protocol','preflight.json':'reproducibility','registration.json':'reproducibility',
        'history.json':'reproducibility','parent/provenance.json':'reproducibility','runtime.log':'log',SCRIPT.name:'script'}
    manifest=OUT/'archive-files.json'
    save(manifest,dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in files.items() if (OUT/n).is_file()]))
    receipt=client.submit(rid,manifest,status,'原场配对归因与颜色预测。')
    save(OUT/'server-receipt.json',receipt)
    readback(Center(CENTER,TOKEN_FILE),OUT,rid,receipt)
    if status!='completed':
        raise RuntimeError('Failed result archived; inspect log')
    print('Verified',receipt['receipt_sha256'],flush=True)


def unpack(bits):
    return (bits.astype(np.uint32)<<16).view(np.float32).astype(np.float64)


def matrix(name,rows=None):
    index=read(MDL/'model.safetensors.index.json')['weight_map']
    path=MDL/index[name]
    shape,offset=bf16_range(path,name)
    data=np.memmap(path,dtype='<u2',mode='r',offset=offset,shape=shape)
    # Cast in small row chunks to avoid two full-size temporary doubles.
    if rows is None and len(shape)==2:
        out=np.empty(shape,dtype='d')
        for j in range(0,len(out),128):
            out[j:j+128]=unpack(data[j:j+128])
        return out
    return unpack(data if rows is None else data[rows])


class Readout:
    def __init__(self,choices):
        tokens=sorted({v for s in choices for v in s})
        self.groups=[[tokens.index(v) for v in ids] for ids in choices]
        self.w=matrix('lm_head.weight',tokens)*matrix('model.norm.weight')
        self.down=matrix('model.layers.39.mlp.down_proj.weight')
        self.projected=self.w@self.down
        self.eps=read(MDL/'config.json')['rms_norm_eps']

    def scores(self,x):
        r=(np.mean(x*x,axis=-1,keepdims=True)+self.eps)**-.5
        v=(x@self.w.T)*r
        scores=np.stack([logsumexp(v[...,g],axis=-1) for g in self.groups],-1)
        return scores-scores.mean(-1,keepdims=True)

    def gradient(self,x):
        r=(np.mean(x*x)+self.eps)**-.5
        z=self.w@x
        dot=x@self.down
        alpha=np.zeros((11,len(z)))
        for j,g in enumerate(self.groups):
            alpha[j,g]=softmax(z[g]*r)
        alpha-=alpha.mean(0)
        return r*(alpha@self.projected)-(r**3/len(x))*(alpha@z)[:,None]*dot


def panel(stage,qs,original):
    with np.load(SRC/(stage+'-B39.npz'),allow_pickle=False) as f:
        ids=f['ids'].tolist()
        if len(ids)!=len(set(ids)) or len(ids)!=264:
            raise ValueError('Unexpected archive')
        pick=[i for i,k in enumerate(ids) if qs[k]['task']=='colour']
        vals={k:unpack(f[k][pick]) for k in ('a','post','y')}
    ordered=[qs[ids[i]] for i in pick]
    v=np.array([original[q['case_id']]['color_scores'] for q in ordered])
    vals['target']=v-v.mean(1,keepdims=True)
    lookup={(q['family_id'],q['mode'],q['frame'],q['part']):i for i,q in enumerate(ordered)}
    if len(lookup)!=176 or len(set(q['family_id'] for q in ordered))!=22:
        raise ValueError('Expected 22 genera and 176 distinct colour prompts')
    pairs={}
    for q in ordered:
        if q['part']!='fruit':
            continue
        key=(q['family_id'],q['mode'],q['frame'])
        idx=[lookup[key+(part,)] for part in ('flower','fruit')]
        if set(ordered[idx[0]]['answers'])&set(q['answers']):
            raise ValueError('Ambiguous flower vs fruit reference')
        pairs[key]=(idx,ordered[idx[0]],q)
    return vals,pairs


def feature(panel_data,keys,math,mean_a,verify=False):
    vals,lookup=panel_data
    pairs=np.array([lookup[k][0] for k in keys])
    flower,fruit=pairs.T
    delta=vals['a'][fruit]-vals['a'][flower]
    if mean_a is None:
        mean_a=delta.mean(0)
    events=[[] for _ in COLORS]
    sums=np.zeros((11,17408))
    error=0.
    for j,(f,r) in enumerate(pairs):
        mid=(vals['post'][f]+vals['post'][r])/2
        deriv=math.gradient(mid)
        if verify:
            u=(31+j*211)%17408
            step=.001*math.down[:,u]
            numeric=(math.scores(mid+step)-math.scores(mid-step))/.002
            error=max(error,float(abs(deriv[:,u]-numeric).max()))
        mag=np.abs(deriv*(delta[j]-mean_a))
        if not np.isfinite(mag).all():
            raise ValueError('Non-finite unit attribution')
        sums+=mag
        for c,vector in enumerate(mag):
            events[c].append(set(np.argsort(-vector,kind='stable')[:12].tolist()))
    return events,sums,mean_a,error


def raw_predictions(vals,idx,math,groups):
    pair=np.asarray(idx)
    unique,inverse=np.unique(pair,return_inverse=True)
    inv=inverse.reshape(pair.shape)
    post=vals['post'][unique]
    a=vals['a'][unique]
    base=math.scores(post)
    outputs={'post':np.diff(base[inv],axis=1)[:,0]}
    # Each colour may have its own group; scores are centered across eleven
    # colours before taking its column, using precisely that group's residual.
    for name,candidates in groups.items():
        v=np.empty((len(unique),11))
        for c,us in enumerate(candidates):
            if us:
                edited=post+a[:,us]@math.down[:,us].T
                v[:,c]=math.scores(edited)[:,c]
            else:
                v[:,c]=base[:,c]
        v-=v.mean(1,keepdims=True)
        outputs[name]=np.diff(v[inv],axis=1)[:,0]
    return outputs


def test_graph(events,members,seed):
    if not members:
        return dict(passed=False,reason='No discovery group',members=[])
    rows=[s.copy() for s in events]
    group=set(members)
    def count():
        return sum((k:=len(s&group))*(k-1)//2 for s in rows)
    observed=count()
    counts=Counter(i for s in rows for i in s)
    rng=random.Random(seed)
    trade(rows,20*len(rows),rng)
    null=[]
    for _ in range(1999):
        trade(rows,2*len(rows),rng)
        null.append(count())
    if counts!=Counter(i for s in rows for i in s) or any(len(s)!=12 for s in rows):
        raise ValueError('Invalid fixed-margin null')
    p=min(1.,44*(1+int((np.array(null)>=observed).sum()))/2000)
    return dict(members=members,observed=observed,null_mean=float(np.mean(null)),adjusted_p=p,passed=p<=.05 and observed>=3)


def comparison(err,base):
    d=base-err
    n=int(np.count_nonzero(d))
    p=min(1.,8*binomtest(int((d>0).sum()),n,.5,alternative='greater').pvalue) if n else 1.
    return dict(wins=int((d>0).sum()),adjusted_p=p,passed=bool(p<=.05 and err.mean()<=.90*base.mean()))


def log(message):
    print(message,flush=True)
    with (OUT/'runtime.log').open('a',encoding='utf-8') as stream:
        print(message,file=stream)


def compute():
    start=monotonic()
    work=OUT
    plan=read(OUT/'protocol.json')
    selection=plan['analysis']['selection']
    qp=OUT/'questions.jsonl'
    if file_sha(Path(__file__))!=selection['dependencies'][SCRIPT.name] or file_sha(qp)!=selection['files']['questions.jsonl']:
        raise ValueError('Frozen code or input mismatch')
    qs={r['case_id']:r for r in lines(qp)}
    original={r['case_id']:r for r in lines(SRC/'case_results.jsonl')}
    log('0/4 held panels. Loading archived BF16 fields and local readout weights on CPU.')
    math=Readout(selection['palette'])
    train=panel('discovery',qs,original)
    fit=sorted(k for k in train[1] if k[1:]==('common',0))
    ev,means,mean_a,graderr=feature(train,fit,math,None,verify=True)
    if graderr>1e-5:
        raise ValueError('Analytic gradient calibration failed')
    communities=[select(e)[0] for e in ev]
    top=[np.argsort(-v,kind='stable')[:32].tolist() for v in means]
    groups={'community':communities,'top32':top}
    rng=np.random.default_rng(SEED)
    # Each control has one random group per colour, kept fixed across all panels.
    for j in range(64):
        groups[f'random{j}']=[rng.choice(17408,32,replace=False).tolist() for _ in COLORS]
    save(work/'groups.json',dict(colours=COLORS,communities=communities,top32=top,controls={k:v for k,v in groups.items() if k.startswith('random')},
                                 fit_genera=[k[0] for k in fit]))
    def targets(vals,ix):
        return np.diff(vals['target'][np.array(ix)],axis=1)[:,0]
    ix=[train[1][k][0] for k in fit]
    y=targets(train[0],ix)
    raw=raw_predictions(train[0],ix,math,groups)
    offsets={k:(y-v).mean(0) for k,v in raw.items()}
    train_mean=y.mean(0)
    held=panel('held',qs,original)
    if set(k[0] for k in held[1])&set(k[0] for k in fit):
        raise ValueError('Overlapping discovery and evaluation genera')
    actual=np.concatenate([u[0]['target'] for u in (train,held)])
    approx=np.concatenate([math.scores(u[0]['y']) for u in (train,held)])
    calibration=dict(rows=len(actual),max_centered_error=float(abs(actual-approx).max()),
                     matching_pool_winner=int((actual.argmax(1)==approx.argmax(1)).sum()),gradient_error=graderr)
    cal=calibration['max_centered_error']<=.51 and calibration['matching_pool_winner']>=.98*len(actual)
    panels={}
    rows=[]
    for j,(mode,frame) in enumerate((('common',0),('common',1),('latin',0),('latin',1))):
        keys=sorted(k for k in held[1] if k[1:]==(mode,frame))
        ix=[held[1][k][0] for k in keys]
        val=targets(held[0],ix)
        xe=raw_predictions(held[0],ix,math,groups)
        pred={k:v+offsets[k] for k,v in xe.items()}
        pred['mean']=np.broadcast_to(train_mean,val.shape)
        errors={k:np.abs(val-v).mean(1) for k,v in pred.items()}
        events,_,_,_=feature(held,keys,math,mean_a)
        graph={c:test_graph(events[i],communities[i],SEED+11*j+i) for i,c in enumerate(COLORS)}
        show=['mean','post','community','top32']
        metrics={k:dict(mae=float(errors[k].mean()),strongest_gain_hits=int((pred[k].argmax(1)==val.argmax(1)).sum())) for k in show}
        both=changes=0
        for i,key in enumerate(keys):
            _,f,r=held[1][key]
            a,b=[original[q['case_id']] for q in (f,r)]
            both+=bool(a['correct'] and b['correct'])
            changes+=a['first_token_id']!=b['first_token_id']
            rows.append(dict(case_id='|'.join(map(str,key)),genus=key[0],mode=mode,frame=frame,noun=f['noun'],alias=f['alias'],
                source_ids=[f['case_id'],r['case_id']],reference=[f['answers'],r['answers']],answer=[a['output'],b['output']],
                eos=[a['eos'],b['eos']],native_target=val[i].tolist(),predictions={k:pred[k][i].tolist() for k in show},
                top_events={c:sorted(events[k][i]) for k,c in enumerate(COLORS)}))
        random_mae=[float(errors[f'random{k}'].mean()) for k in range(64)]
        panels[f'{mode}-{frame}']=dict(n=len(keys),metrics=metrics,organ_change_first=changes,both_external_correct=both,
            post_vs_mean=comparison(errors['post'],errors['mean']),top32_vs_post=comparison(errors['top32'],errors['post']),
            random_range=[min(random_mae),max(random_mae)],random_sets_beaten=int(np.sum(np.asarray(random_mae)>errors['top32'].mean())),graph=graph)
        write_jsonl(work/'case_results.jsonl',rows)
        log(f'{j+1}/4 held panels, {len(rows)}/88 paired results, elapsed {monotonic()-start:.1f}s, ETA {(monotonic()-start)*(3-j)/(j+1):.1f}s.')
    conclusion=dict(calibration=calibration,calibrated=cal,panels=panels,distinct_held_genera=22,
        pre_predicts=bool(cal and all(p['post_vs_mean']['passed'] for p in panels.values())),
        top32_increment=bool(cal and all(p['top32_vs_post']['passed'] for p in panels.values())),
        confirmed_graphs=[c for c in COLORS if cal and all(p['graph'][c]['passed'] for p in panels.values())],
        scope='Retrospective local observations and continuous CPU readout; no native ablation or first layer localization.',
        new_gpu_seconds=0,elapsed_seconds=monotonic()-start)
    save(work/'conclusion.json',conclusion)


if __name__=='__main__':
    if sys.argv[1]=='launch':
        raise SystemExit(launch())
