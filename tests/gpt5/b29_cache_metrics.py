"""Prespecified second-token measurements and sense-level decision rules."""
import re
import numpy as np

def punctuation_ids(tokenizer,size):
    # Count tokens made entirely of ASCII punctuation after stripping whitespace.
    import string
    return [i for i in range(size) if (s:=tokenizer.decode([i],skip_special_tokens=False).strip()) and all(c in string.punctuation for c in s)]

def measure(logits,choices,punctuation):
    import torch
    z=logits.double()
    lp=z.log_softmax(-1)
    return dict(lp=lp,p=lp.exp(),z=z,colors=torch.stack([lp[:,ids].logsumexp(-1).exp() for ids in choices],1),punct=lp[:,punctuation].logsumexp(-1).exp())

def metrics(native,res):
    t=__import__('torch')
    lp,p,z=res['lp'],res['p'],res['z'];logit0=native['z']
    top=z.argmax(-1);win=z.gather(1,top[:,None]);others=z.clone();others.scatter_(1,top[:,None],-float('inf'))
    nxt=others.argmax(-1);second=others.gather(1,nxt[:,None])
    kl=(native['p']*(native['lp']-lp)).sum(-1)
    assert bool((kl>=-1e-12).all())
    return [dict(kl=max(0.,float(kl[i])),tv=float(.5*(p[i]-native['p'][i]).abs().sum()),top=int(top[i]),winner=float(win[i,0]),
        runner=int(nxt[i]),runner_logit=float(second[i,0]),tied=bool(win[i,0]==second[i,0]),changed_logits=int((z[i]!=logit0[i]).sum()),max_logit_delta=float((z[i]-logit0[i]).abs().max()),
        colour_mass=res['colors'][i].cpu().tolist(),punct_mass=float(res['punct'][i])) for i in range(len(z))]

def summarize(data):
    results={}
    panels={'primary':lambda r:r['panel']!='control','holdout':lambda r:r['panel']=='holdout','audit':lambda r:r['panel']=='audit'}
    for col in ('gray','green'):
        for i in range(2):
            panels[f'{col}/{i}']=lambda r,c=col,f=i:r['expected']==c and r['frame']==f
    for name,select in panels.items():
        total=[r for r in data if select(r)];rr=[r for r in total if r['eligible']]
        out=dict(n=len(total),eligible=len(rr),independent_senses=len({r['sense'] for r in rr}),pass_gate=False)
        if rr:
            def field(k,tag):return np.array([r['metrics'][tag][k] for r in rr])
            assert len(rr)==out['independent_senses']
            h,rot=field('kl','head_cache'),field('kl','rotate_cache')
            e=h-rot;rng=np.random.default_rng(3249)
            low,high=np.quantile(e[rng.integers(len(e),size=(80000,len(e)))].mean(1),[.0005,.9995])
            floor=max(1e-6,max(field('kl','noop')),max(field('kl','restored')),max(field('kl','native_cache')))
            top=field('top','native')
            out.update(head_mean=float(h.mean()),rotate_mean=float(rot.mean()),mean_difference=float(e.mean()),median_difference=float(np.median(e)),positive=int((e>0).sum()),
                head_distinct=int((field('changed_logits','head_cache')>0).sum()),head_different_token=int((field('top','head_cache')!=top).sum()),rotate_different_token=int((field('top','rotate_cache')!=top).sum()),
                interval999=[float(low),float(high)],noise_floor=float(floor),pass_gate=bool(len(rr)>=max(12,.8*len(total)) and np.median(e)>0 and (e>0).mean()>.5 and low>floor))
        results[name]=out
    return results
