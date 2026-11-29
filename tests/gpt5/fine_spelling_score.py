"""Compute the prespecified two cross-case transfers, same-spelling baselines and controls."""
from collections import Counter,defaultdict
import numpy as np
from scipy.stats import rankdata
from fine_spelling_history import D,REQUEST,FINE,read,save,file_sha
from fine_request_score import residuals,centred_direction
from unaided_colour_memory import lines,write_lines

def panels(rows):
    req=read(REQUEST/'matches.json')
    fit=sorted(r['id'] for r in rows if r['panel']=='reference' and r['stage']=='fit')
    test=sorted(k for k,v in req.items() if v['eligible'])
    donors={k:req[k]['donor'] for k in test}
    ref={r['id']:r for r in rows if r['panel']=='reference'}
    frames=read(REQUEST/'material.json')['request']['frames']
    for f in (0,1):
        if not frames[str(f)]['individually_passed']:continue
        target={a:{r['id']:r for r in rows if r['panel']=='request' and r['frame']==f and r['attribute']==a} for a in ('color','shape')}
        yield f'request-{f}',ref,target,fit,test,donors
    meta=lines(FINE/'items.jsonl');matched=read(FINE/'matches.json')
    fit=sorted(m['noun'] for m in meta if m['primary'] and m['split']=='discovery')
    test=sorted(k for k,v in matched.items() if v['eligible'])
    donors={k:matched[k]['donor'] for k in test}
    for f in (0,1):
        frames=[{r['id']:r for r in rows if r['panel']=='survey' and r['frame']==i} for i in (f,1-f)]
        yield f'survey-{f}',frames[0],{'color':frames[1]},fit,test,donors

def values(r,form,inds):
    if form=='pooled':return np.logaddexp.reduce(np.array([[r['values'][f][j] for j in inds] for f in ('lower','title','space_lower','space_title')]),axis=0)
    return np.array([r['values'][form][j] for j in inds])

def profile(data,form,inds,fit):
    prepared={k:dict(expected=r['expected'],measured=dict(fine=values(r,form,inds),group=r['basic_groups'])) for k,r in data.items()}
    return residuals(prepared,fit)[0]

def coverage(rows,forms):
    groups=defaultdict(list)
    for r in rows:
        groups['全部原题记录'].append(r)
        if r['unique_id']==r['case_id']:groups['唯一输入'].append(r)
        groups[r['panel']+'-'+str(r['frame'])+'-'+r['attribute']].append(r)
    out={}
    for label,rs in groups.items():
        out[label]=dict(rows=len(rs),eos=sum(r['eos'] for r in rs),forms={f:{k:sum(bool(r['outcomes'][f][k]) for r in rs) for k in ('first','starts','exact')} for f in forms})
    return out

def score():
    m=read(D/'spelling.json');rows=lines(D/'case_results.jsonl');forms=m['forms']
    common=[m['words'].index(w) for w in m['common']];four=[m['words'].index(w) for w in m['all_four']]
    combinations=[(a,b,'primary',common) for a in forms[:2] for b in forms[:2]]
    combinations.extend((a,b,'supplement',four) for a,b in [('space_lower','space_lower'),('space_title','space_title'),('space_lower','space_title'),('space_title','space_lower'),('pooled','pooled')])
    experiments=list(panels(rows));seals={};sources=[];per=[];summaries={}
    for tag,src,_,fit,test,donors in experiments:
        assert not set(fit)&set(test) and all(donors[k] in fit and src[donors[k]]['expected']==src[k]['expected'] for k in test)
        for a,b,category,inds in combinations:
            if len(inds)<6:continue
            key=f'{tag}/{category}/{a}';indices=[m['words'][i] for i in inds]
            if key in seals:continue
            vectors=profile(src,a,inds,fit)
            seals[key]=dict(fit=fit,evaluation=test,words=indices)
            for k in test:
                sources.append(dict(key=key,identity=k,source=src[k]['case_id'],wrong=src[donors[k]]['case_id'],
                    own=vectors[k].tolist(),other=vectors[donors[k]].tolist()))
    write_lines(D/'source-forecasts.jsonl',sources);save(D/'forecast-seal.json',dict(groups=seals,sha=file_sha(D/'source-forecasts.jsonl')))
    predictions={(r['key'],r['identity']):r for r in lines(D/'source-forecasts.jsonl')}
    assert file_sha(D/'source-forecasts.jsonl')==read(D/'forecast-seal.json')['sha']
    for tag,src,targets,fit,test,donors in experiments:
        n=len(test);rng=np.random.default_rng(3261)
        colours=np.array([src[k]['expected'] for k in test])
        boot=rng.integers(n,size=(30000,n));shuf=np.tile(np.arange(n),(3999,1))
        for c in sorted(set(colours)):
            ix=np.flatnonzero(colours==c);shuf[:,ix]=np.stack([rng.permutation(ix) for _ in range(3999)])
        word_orders={d:np.stack([rng.permutation(d) for _ in range(3999)]) for d in sorted({len(q[3]) for q in combinations if len(q[3])>=6})}
        cached={};group={}
        for a,b,category,inds in combinations:
            if len(inds)<6:continue
            zkey=f'{tag}/{category}/{a}';ts=[predictions[zkey,k] for k in test];own=np.array([t['own'] for t in ts]);wrong=np.array([t['other'] for t in ts]);delta=own-wrong
            arms={};effect={};null_id={};null_word={}
            order=word_orders[len(inds)]
            for arm,data in targets.items():
                ck=(arm,b,tuple(inds))
                if ck not in cached:cached[ck]=profile(data,b,inds,fit)
                target=np.array([cached[ck][k] for k in test])
                sim=(own*target).sum(1);mismatch=(wrong*target).sum(1);I=sim-mismatch
                effect[arm]=I
                null_id[arm]=((target@own.T)[np.arange(n)[None,:],shuf]-mismatch).mean(1)
                # Shuffle which lexical dimension is called which word. Same shuffle for the own and donor vectors.
                table=delta.T@target/n
                null_word[arm]=table[order,np.arange(len(inds))[None,:]].sum(1)
                ranks=[];matches=[];ties=[];wrongranks=[]
                for j,k in enumerate(test):
                    u=values(src[k],a,inds);v=values(data[k],b,inds);w=values(src[donors[k]],a,inds)
                    rank=lambda z:float(centred_direction(rankdata(z))@centred_direction(rankdata(v)))
                    ranks.append(rank(u));wrongranks.append(rank(w))
                    matches.append(int(np.argmax(u))==int(np.argmax(v)))
                    maxima=(u==u.max(),v==v.max());ties.append(bool(np.logical_and(*maxima).any()))
                    per.append(dict(panel=tag,source_form=a,target_form=b,subset=category,case_id=data[k]['case_id'],identity=k,source=ts[j]['source'],wrong=ts[j]['wrong'],arm=arm,own=float(sim[j]),other=float(mismatch[j]),gain=float(I[j]),
                        rank=ranks[-1],wrong_rank=wrongranks[-1],source_top=[m['words'][inds[int(i)]] for i in np.flatnonzero(maxima[0])],target_top=[m['words'][inds[int(i)]] for i in np.flatnonzero(maxima[1])]))
                arms[arm]=dict(own=float(sim.mean()),other=float(mismatch.mean()),gain=float(I.mean()),positive=int((I>0).sum()),rank=float(np.mean(ranks)),wrong_rank=float(np.mean(wrongranks)),top=int(sum(matches)),top_with_ties=int(sum(ties)))
            if 'shape' in targets:
                for obj in (effect,null_id,null_word):obj['additional']=obj['color']-obj['shape']
            measures={}
            for name,dist in effect.items():
                avg=float(dist.mean());lo,hi=np.quantile(dist[boot].mean(1),[.025/8,1-.025/8])
                pi=(1+int((null_id[name]>=avg-1e-12).sum()))/4000
                pw=(1+int((null_word[name]>=avg-1e-12).sum()))/4000
                numeric=bool(avg>=.05 and lo>0 and max(pi,pw)<=.00625)
                measures[name]=dict(mean=avg,positive=int((dist>0).sum()),lo=float(lo),hi=float(hi),p_identity=pi,p_words=pw,above_numerical_threshold=numeric)
            group[a+'-'+b]=dict(arms=arms,measures=measures,n=n,words=len(inds),hues=dict(Counter(colours.tolist())))
        summaries[tag]=group
    write_lines(D/'family-metrics.jsonl',per)
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],coverage=coverage(rows,forms),panels=summaries,words=len(common),four_words=len(four),
        enough_words=len(common)>=12,both_request_frames=all(x['individually_passed'] for x in read(REQUEST/'material.json')['request']['frames'].values()),
        all_fourteen=len(common)==14,notes='总体确认同时需要词数、原行为门及双向统计门。子集估计为条件描述。'))
    print('Word-form pairs',len(common),'tables',list(summaries),'comparisons',len(per),flush=True)
