"""Cross-genus tests of name-terminal states for native fruit choice and external colour labels."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest

import plant_organ_colour_layers as net
from green_source_shape_technical import MDL,file_sha,read,save,write_questions

BLOCKS=(8,16,24,31)
COLORS=net.COLORS
RULES=dict(
    question='Before the word fruit is visible, does a name-terminal state add cross-genus information about the model\'s fruit-colour logits or reference-listed fruit colours, controlling spelling, embedding, length and plant family?',
    targets='Two distinct 11-vectors, native mean-centered grouped model logits and external binary membership in the fruit reference list. Labels never enter predictors at test time. Report per-genus mean absolute logit error and mean squared error of reference memberships (clip fitted scores to [0,1] for membership only).',
    prediction='Train only the 48 previous common names in frame 0. Fixed multivariate kernel ridge lambda=.5. Prior = training target mean. Static baseline uses equal-weight unit-train-energy kernels for botanical family, name character trigrams, length geometry, mean and last name input embedding. At B8,16,24,31 separately average the static kernel and the native name-terminal kernel 1:1 to keep total train energy constant. Each kernel is centered using training rows. No access to final output, true references, reference-set size, generated answer, or later token in any test predictor.',
    gate='Each block and target requires >=10% lower mean error versus BOTH baselines in EACH name x frame panel on all new genera, one-sided exact paired sign p times 64 <=.05. Ties excluded. Comparisons 4 blocks x 2 targets x 4 panels x 2 baselines. Report every cell. The four measurements per genus are dependent. Reference-prior reflects training colour frequencies; report prevalence shift and unseen colours.',
    controls='Name begins and ends at actual overlapping tokenizer offsets. Field before the name must be exactly equal in matched frame, token prefix, location and input length across different genera (>=75% rows eligible). hs0 at name end must equal native embedding table. Require old 192 fruit rows to match all archived first IDs and max centered score error <=.51. Report comparison against archived old full answers. Old training panel and old counterexamples are open. Only uncensored exact lowercase free answers are eligible for the separate 75% reference hit and 90% format behavior gate in every new panel. No physical causal interventions in this experiment.',
    pairs='Describe same final red in each cohort, name/frame. Pair one in-reference with one out-of-reference red, or a B32-negative recovered red with one persisting error. Match exactly on botanical family, reference set size, name token count and number of words, one genus per side within a panel/stratum, lexicographic ties. B32 status from earlier 22-genera calibrated readout. Keep unmatched examples, loose counterparts and denominators explicitly separate. Report fixed B24 external red score ordering on matched new pairs only; require >=12 pairs in every panel for inference. Never pool repeated genera or select cases for primary prediction.')


def sparse_features(items):
    features=sorted({f for item in items for f in item})
    return np.array([[f in item for f in features] for item in items],dtype='d')


def kernels(values,fit):
    """Train-only centering and scaling. Test and training rows use the same feature map."""
    x=np.asarray(values,dtype='d')
    x=x-x[fit].mean(0)
    size=np.square(x[fit]).sum(1).mean()
    if size<1e-14:
        return np.zeros((len(x),len(fit)))
    return (x@x[fit].T)/size


def regression(kernel,fit,y):
    a=kernel[fit]+.5*np.eye(len(fit))
    center=y[fit].mean(0)
    return center+kernel@np.linalg.solve(a,y[fit]-center)


def get_fields(work,qs,choices):
    ids=sorted({t for group in choices for t in group})
    groups=[[ids.index(t) for t in g] for g in choices]
    w=net.local.matrix('lm_head.weight',ids)*net.local.matrix('model.norm.weight')
    eps=read(MDL/'config.json')['rms_norm_eps']
    values=[]
    name_fields=[]
    equal=0
    matched=0
    embed_count=0
    prefix_counts=defaultdict(set)
    prefix_digests={}
    import hashlib
    endings=sorted({q['input_ids'][q['sites'][1]] for q in qs})
    table=dict(zip(endings,net.local.matrix('model.embed_tokens.weight',endings)))
    for offset in range(0,len(qs),8):
        batch=qs[offset:offset+8]
        with np.load(work/f'fields-{offset//8:02}.npz',allow_pickle=False) as f:
            if f['case_ids'].tolist()!=[q['case_id'] for q in batch] or f['sites'].tolist()!=[q['sites'] for q in batch]:
                raise ValueError('Field identity mismatch')
            bits=f['hs']
            for j,q in enumerate(batch):
                pre,name,_=q['sites']
                key=(q['frame'],pre,len(q['input_ids']),tuple(q['input_ids'][:pre+1]))
                prefix_counts[key].add(q['family_id'])
                prefix_digests[q['case_id']]=(key,hashlib.sha256(bits[j,:,0].tobytes()).hexdigest())
                emb=net.local.unpack(bits[j,0,1])
                embed_count+=int(np.array_equal(table[q['input_ids'][name]],emb))
            native=net.local.unpack(bits)
            z=(native@w.T)/np.sqrt((native*native).mean(-1,keepdims=True)+eps)
            s=np.stack([logsumexp(z[...,g],axis=-1) for g in groups],axis=-1)
            values.extend(s-s.mean(-1,keepdims=True))
            name_fields.extend(native[:,[b+1 for b in BLOCKS],1])
    hashes=defaultdict(set)
    for key,sha in prefix_digests.values():
        hashes[key].add(sha)
    for key,_ in prefix_digests.values():
        if len(prefix_counts[key])>=2:
            matched+=1
            equal+=len(hashes[key])==1
    return np.stack(values),np.stack(name_fields),dict(prefix_matched=matched,prefix_equal=int(equal),embedding_matches=embed_count)


def static_kernel(qs,fit):
    words=[[q['input_ids'][i] for i in q['span']] for q in qs]
    ids=sorted({v for row in words for v in row})
    table=dict(zip(ids,net.local.matrix('model.embed_tokens.weight',ids)))
    names=[' '+q['display'].lower()+' ' for q in qs]
    features=[sparse_features([{q['botanical_family']} for q in qs]),
        sparse_features([{n[i:i+3] for i in range(len(n)-2)} for n in names]),
        [[len(w),len(q['display']),len(q['display'].split()),q['span'][0]] for w,q in zip(words,qs)],
        [np.mean([table[i] for i in w],axis=0) for w in words],
        [table[w[-1]] for w in words]]
    return sum(kernels(v,fit) for v in features)/len(features)


def paired_controls(records):
    out={}
    for cohort in ('fit','held'):
        for mode in ('common','latin'):
            for frame in (0,1):
                selected=[r for r in records if (r['cohort'],r['mode'],r['frame'],r['output'])==(cohort,mode,frame,'red') and r['eos']]
                groups=defaultdict(list)
                for r in selected:
                    groups[r['family'],len(r['refs']),r['name_tokens'],r['name_words']].append(r)
                variants={}
                for typ in ('same_red','late_recovery'):
                    matches=[]
                    for group in groups.values():
                        rows=sorted(group,key=lambda r:r['genus'])
                        if typ=='late_recovery':
                            rows=[r for r in rows if r['b32_reference_margin']<0]
                        good=[r for r in rows if r['correct']]
                        wrong=[r for r in rows if not r['correct']]
                        for a,b in zip(good,wrong):
                            pair=dict(right=a['id'],wrong=b['id'])
                            if cohort=='held':
                                delta=a['pred']['B24']['reference'][8]-b['pred']['B24']['reference'][8]
                                pair['red_reference_advantage']=delta
                            matches.append(pair)
                    variants[typ]=dict(pairs=matches,n=len(matches),enough=len(matches)>=12,
                        unmatched=[r['id'] for r in selected if r['id'] not in {p[k] for p in matches for k in ('right','wrong')}])
                out[f'{cohort}/{mode}/{frame}']=dict(red=len(selected),correct=[r['id'] for r in selected if r['correct']],
                    wrong=[r['id'] for r in selected if not r['correct']],late_right=[r['id'] for r in selected if r['correct'] and r['b32_reference_margin']<0],**variants)
    return out


def analyze(work,qs,outputs,choices,old,frozen):
    s,name_fields,tech=get_fields(work,qs,choices)
    logits=np.array([r['scores'] for r in outputs])
    logits-=logits.mean(1,keepdims=True)
    labels=np.array([[c in q['answers'] for c in COLORS] for q in qs],dtype='d')
    fit=[i for i,q in enumerate(qs) if (q['cohort'],q['mode'],q['frame'])==('fit','common',0)]
    held=[i for i,q in enumerate(qs) if q['cohort']=='held']
    old_indices=[i for i,q in enumerate(qs) if q['cohort']=='fit']
    assert len(fit)==48 and len(held)//4>=24 and len(old_indices)==192
    reference=np.array([old[qs[i]['case_id']]['scores'] for i in old_indices])
    reference-=reference.mean(1,keepdims=True)
    tech.update(old_first_matches=sum(outputs[i]['first']==old[qs[i]['case_id']]['first'] for i in old_indices),
        old_completions_reused=len(old_indices),
        old_score_error=float(np.abs(logits[old_indices]-reference).max()),
        terminal_error=float(np.abs(s[:,-1,2]-logits).max()))
    tech['passed']=bool(tech['prefix_matched']>=.75*len(qs) and tech['prefix_equal']==tech['prefix_matched']
        and tech['embedding_matches']==len(qs) and tech['old_first_matches']==192 and tech['old_score_error']<=.51)
    baseline=static_kernel(qs,fit)
    y=np.column_stack((logits,labels))
    estimates={'prior':np.broadcast_to(y[fit].mean(0),y.shape).copy(),'static':regression(baseline,fit,y)}
    for j,b in enumerate(BLOCKS):
        estimates[f'B{b}']=regression((baseline+kernels(name_fields[:,j],fit))/2,fit,y)
    for pred in estimates.values():
        pred[:,11:]=np.clip(pred[:,11:],0,1)
    loss={m:np.column_stack((np.abs(v[:,:11]-logits).mean(1),np.square(v[:,11:]-labels).mean(1))) for m,v in estimates.items()}
    records=[]
    for i,(q,r) in enumerate(zip(qs,outputs)):
        b32=np.array(frozen['ymean'])+frozen['slope']*(s[i,33,2]-frozen['xmean'])
        inside=labels[i].astype(bool)
        row=dict(id=q['case_id'],genus=q['family_id'],family=q['botanical_family'],display=q['display'],cohort=q['cohort'],frame=q['frame'],
            mode=q['mode'],name_tokens=len(q['span']),name_words=len(q['display'].split()),sites=q['sites'],refs=q['answers'],output=r['output'],
            eos=r['eos'],correct=r['correct'],valid=r['valid'],actual=logits[i].tolist(),b32_reference_margin=float(b32[inside].max()-b32[~inside].max()))
        if q['cohort']=='held':
            row['pred']={m:dict(native=v[i,:11].tolist(),reference=v[i,11:].tolist(),error=loss[m][i].tolist()) for m,v in estimates.items()}
        records.append(row)
    metrics={}
    behavior={}
    for mode in ('common','latin'):
        for frame in (0,1):
            ix=[i for i in held if qs[i]['mode']==mode and qs[i]['frame']==frame]
            panel=f'{mode}-{frame}'
            valid=sum(outputs[i]['valid'] for i in ix)
            hits=sum(outputs[i]['correct'] for i in ix)
            behavior[panel]=dict(valid=valid,correct=hits,n=len(ix),passed=bool(valid>=.9*len(ix) and hits>=.75*len(ix)))
            metrics[panel]={}
            for b in BLOCKS:
                model=f'B{b}'
                entries={}
                for target,j in [('native',0),('reference',1)]:
                    comparisons={}
                    for ref in ('prior','static'):
                        a=loss[ref][ix,j]
                        z=loss[model][ix,j]
                        wins=int((z<a).sum())
                        n=int((z!=a).sum())
                        adj=min(1.,64*binomtest(wins,n,.5,alternative='greater').pvalue) if n else 1.
                        gain=float(1-z.mean()/a.mean()) if a.mean()>0 else None
                        comparisons[ref]=dict(base=float(a.mean()),error=float(z.mean()),gain=gain,wins=wins,adjusted_p=adj,
                            passed=bool(gain is not None and gain>=.10 and adj<=.05))
                    entries[target]=comparisons
                metrics[panel][model]=entries
    gates={t:{f'B{b}':bool(tech['passed'] and all(metrics[p][f'B{b}'][t][m]['passed'] for p in metrics for m in ('prior','static')))
        for b in BLOCKS} for t in ('native','reference')}
    pairs=paired_controls(records)
    write_questions(work/'name-predictions.jsonl',records)
    save(work/'same-red.json',pairs)
    np.savez_compressed(work/'site-colour-readouts.npz',ids=[q['case_id'] for q in qs],scores=s)
    replay(work,qs,records,s)
    return dict(technical=tech,names=len(qs),fit_genera=len(fit),held_genera=len(held)//4,behavior=behavior,gates=gates,metrics=metrics,
        reference_prevalence=dict(colours=COLORS,fit=labels[fit].sum(0).astype(int).tolist(),
            held=labels[held[::4]].sum(0).astype(int).tolist()),behavior_gate=all(v['passed'] for v in behavior.values()),
        enough_matched_red=all(pairs[f'held/{m}/{f}']['same_red']['enough'] for m in ('common','latin') for f in (0,1)))


def replay(work,qs,records,s):
    template=Path(__file__).with_name('plant_fruit_name_replay.html')
    lib=net.HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    data=[]
    shards={p.name:file_sha(p) for p in work.glob('fields-*.npz')}
    for i,(q,r) in enumerate(zip(qs,records)):
        data.append(dict(id=r['id'],name=r['display'],input=q['prompt'],refs=r['refs'],out=r['output'],sites=q['sites'],
            token=q['name_end_token'],trace=s[i,:,1].tolist(),answer=s[i,:,2].tolist(),native=r['actual'],slot=i%8,shard=f'fields-{i//8:02}.npz'))
    html=template.read_text(encoding='utf8').replace('/*PLOT*/',lib.read_text(encoding='utf8'))
    html=html.replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    html=html.replace('__DATA__',json.dumps(dict(colors=COLORS,rows=data,shards=shards),ensure_ascii=False).replace('</','<\\/'))
    (work/'name-fruit-3d.html').write_text(html,encoding='utf8')
