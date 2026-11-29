"""Family-isolated co-attribution graph with token-conditional fixed-margin controls."""
from collections import Counter, defaultdict
from itertools import combinations
import random
import numpy as np
from colour_unit_community import OUT, file_sha, lines, read, save, write_lines


def strata(rows,frame):
    grouped=defaultdict(list)
    for r in rows:
        if r['assignment']=='name' and r['representative'] and r['native_valid'] and r['eight_positive'] and r['frame']==frame and r['colour']:
            grouped[r['domain']+'/'+str(r['top_id'])].append(r)
    return {k:v for k,v in sorted(grouped.items()) if len(v)>=4}


def counts(rows):
    margins=Counter();joint=Counter()
    for r in rows:
        s=r['top_units'];margins.update(s);joint.update(combinations(sorted(s),2))
    return margins,joint


def discover():
    groups=strata(lines(OUT/'discovery-rows.jsonl'),0)
    if any(len({r['family'] for r in rs})!=len(rs) for rs in groups.values()):
        raise ValueError('Overlapping independent units within a stratum')
    measured={k:counts(rs) for k,rs in groups.items()}
    freq=Counter();hits=Counter()
    for _,j in measured.values():
        freq.update(j);hits.update(j.keys())
    candidates=[]
    for pair,n in freq.items():
        if n<4 or hits[pair]<2:
            continue
        a,b=pair
        expected=sum(m[a]*m[b]/len(groups[k]) for k,(m,j) in measured.items())
        if n>expected:
            candidates.append(dict(pair=list(pair),observed=n,strata=hits[pair],expected=expected,excess=n-expected))
    candidates.sort(key=lambda r:(-r['excess'],-r['observed'],r['pair']))
    chosen=candidates[:8]
    for r in chosen:
        a,b=r['pair'];p=(a,b)
        r['train']={}
        for k,(m,j) in measured.items():
            n=len(groups[k])
            r['train'][k]=dict(n=n,joint=(j[p]+.5)/(n+1),independent=(m[a]+.5)*(m[b]+.5)/(n+1)**2)
    save(OUT/'frozen-edges.json',dict(discovery=file_sha(OUT/'discovery-fields.npz'),
              candidates=chosen,qualifying_edges=len(candidates),strata={k:len(v) for k,v in groups.items()}))
    print('Frozen',len(chosen),'pairs before computing held-out scores.',flush=True)


def trade(rows,steps,rng):
    for _ in range(steps):
        i,j=rng.sample(range(len(rows)),2)
        a,b=rows[i],rows[j]
        diff=sorted(a^b)
        if len(diff)>2:
            rng.shuffle(diff)
            fixed=a&b; n=len(a)-len(fixed)
            rows[i]=fixed.union(diff[:n]);rows[j]=fixed.union(diff[n:])
        elif diff:
            if rng.getrandbits(1):
                rows[i],rows[j]=b,a


def controls(rows,pair):
    ids=defaultdict(dict)
    for r in rows:
        if r['domain']=='object' and r['frame']==1 and r['representative'] and r['native_valid']:
            ids[r['family']][r['assignment']]=r
    diffs=[]
    inside=lambda r:int(set(pair)<=set(r['top_units']))
    for fid,x in sorted(ids.items()):
        if set(x)!={'name','AB','BA'} or not x['name']['colour'] or x['AB']['colour'] or x['BA']['colour']:
            continue
        diffs.append((fid,inside(x['name'])-(inside(x['AB'])+inside(x['BA']))/2))
    d=np.array([v for _,v in diffs])
    ci=np.quantile(np.random.default_rng(3230).choice(d,(5000,len(d))).mean(1),[.025,.975]).tolist() if len(d) else None
    return dict(pairs=len(d),difference=float(d.mean()) if len(d) else None,ci95=ci,passed=len(d)>=12 and ci[0]>0)


def evaluate():
    ds=lines(OUT/'discovery-rows.jsonl');hs=lines(OUT/'holdout-rows.jsonl')
    fg=read(OUT/'frozen-edges.json');de=strata(ds,0);he=strata(hs,1); matched=sorted(set(de)&set(he))
    edges=fg['candidates'];pairs=[tuple(e['pair']) for e in edges]
    assert not ({(r['domain'],r['family']) for r in ds}&{(r['domain'],r['family']) for r in hs})
    panel=[r for k in matched for r in he[k]]
    domains=Counter(r['domain'] for r in panel);wordcounts=Counter(r['word'] for r in panel)
    family_gate=len(panel)>=20 and sum(n>=8 for n in domains.values())>=2 and len(wordcounts)>=2
    observed=np.zeros(len(edges),int);expect=np.zeros(len(edges));null=np.zeros((999,len(edges)),int)
    brier=[[] for _ in edges]
    rng=random.Random(202611273230)
    for k in matched:
        rs=he[k]; margins,joint=counts(rs);n=len(rs)
        st=[set(r['top_units']) for r in rs]
        for i,(a,b) in enumerate(pairs):
            observed[i]+=joint[a,b]; expect[i]+=margins[a]*margins[b]/n
            odds=edges[i]['train'][k]
            for row in st:
                v=int(a in row and b in row)
                brier[i].append((v-odds['independent'])**2-(v-odds['joint'])**2)
        trade(st,20*n,rng)
        for j in range(999):
            trade(st,5*n,rng)
            for i,(a,b) in enumerate(pairs):
                null[j,i]+=sum(a in row and b in row for row in st)
        assert all(len(row)==8 for row in st) and Counter(v for row in st for v in row)==margins
    outcome=[]
    for i,e in enumerate(edges):
        p=(1+int(sum(null[:,i]>=observed[i])))/1000
        gain=float(np.mean(brier[i])) if brier[i] else None
        adjusted=min(1.,p*len(edges))
        outcome.append(dict(pair=e['pair'],discovery=e['observed'],observed=int(observed[i]),expected=float(expect[i]),
                    null_mean=float(null[:,i].mean()),p=p,adjusted=adjusted,brier_gain=gain,
                    passed=bool(family_gate and observed[i]>expect[i] and adjusted<.05 and gain>0),
                    name_vs_code=controls(hs,e['pair'])))
    full=ds+hs
    for r in full:
        r['frozen_pairs_present']=[list(p) for p in pairs if set(p)<=set(r['top_units'])] if r['native_valid'] else None
        r['held_panel']=r['split']=='holdout' and r['frame']==1 and r['assignment']=='name' and r['representative'] and r['native_valid'] and r['eight_positive'] and r['colour'] and r['domain']+'/'+str(r['top_id']) in matched
    assert sum(r['held_panel'] for r in full)==len(panel)
    write_lines(OUT/'case_results.jsonl',full)
    save(OUT/'conclusion.json',dict(cases=len(full),eligible_replays=sum(r['native_valid'] for r in full),
              complete=len([r for r in full if r['complete_answer'] is not None]),split_counts=[len(ds),len(hs)],
              discovery={k:len(v) for k,v in de.items()},held={k:len(v) for k,v in he.items()},matched=matched,
              held_families=len(panel),domain_counts=dict(domains),word_counts=dict(wordcounts),family_gate=family_gate,
              outcomes=outcome,confirmed=sum(e['passed'] for e in outcome),interventions=0,
              native_failures=[r['case_id'] for r in full if not r['native_valid']],
              report_outputs={k:dict(Counter(r['first'] for r in full if r['assignment']==k)) for k in ['name','AB','BA']}))
    np.savez_compressed(OUT/'null.npz',pairs=np.asarray(pairs,dtype=int).reshape(-1,2),null=null,observed=observed,expected=expect)
    print('Held families',len(panel),'domains',dict(domains),'replicated',sum(e['passed'] for e in outcome),flush=True)
