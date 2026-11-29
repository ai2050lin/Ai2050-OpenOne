"""Assess a frozen choice of another species; resampling unit is the quartet."""
import numpy as np
from flower_prewrite_donor import ARMS

def averages(group):
    by={}
    for r in group:by.setdefault(r['family'],[]).append(r)
    return {a:{m:float(np.mean([np.mean([r['scores'][a][m] for r in b]) for b in by.values()]))
             for m in ('kl','rmse','hit','inclusive','probability','rank')} for a in ARMS} if by else {}


def evaluate(rows,native):
    diff=[r for r in rows if r['near']!='genus']
    assert len(rows)==384 and len({r['family'] for r in rows})==24
    frame_counts=[len({r['family'] for r in diff if r['frame']==f}) for f in range(2,6)]
    separated=len(diff)>=48 and len({r['family'] for r in diff})>=16 and min(frame_counts)>=8
    totals=averages(rows);groups={};tests={};eq={}
    rng=np.random.default_rng(3241)
    for label,group in [('all',rows),('discordant',diff),('clear_discordant',[r for r in diff if not r['near_tie']]),
                        ('same_choice',[r for r in rows if r['near']=='genus']),('near_tie',[r for r in rows if r['near_tie']]),
                        ('tie_word',[r for r in rows if r['ties']]),('changed',[r for r in rows if r['changed']]),
                        ('wrong',[r for r in rows if r['wrong']]),('correct',[r for r in rows if r['correct']]),
                        ('strict',[r for r in rows if r['strict_pair']])]:
        fam=sorted({r['family'] for r in group});frames={str(f+1):averages([r for r in group if r['frame']==f]) for f in range(2,6)}
        groups[label]=dict(n=len(group),families=len(fam),frame_families=[len({r['family'] for r in group if r['frame']==f}) for f in range(2,6)],
                           means=averages(group),frames=frames,hits={a:sum(r['scores'][a]['hit'] for r in group) for a in ARMS})
        if label not in ('all','discordant') or not fam:continue
        indices=rng.integers(0,len(fam),(10000,len(fam)));tests[label]={}
        for m in ('kl','rmse','hit'):
            sign=1 if m=='hit' else -1
            matrix=np.array([[np.mean([r['scores'][a][m] for r in group if r['family']==f]) for a in ('nearest','genus','same')] for f in fam])
            v=sign*(matrix[:,0]-matrix[:,1]);lower=float(np.quantile(v[indices].mean(1),.025))
            gain=float(v.mean()/matrix[:,1].mean()) if matrix[:,1].mean() else None
            every=all(b and sign*(b['nearest'][m]-b['genus'][m])>0 for b in frames.values())
            tests[label][m]=dict(delta=float(v.mean()),relative=gain,lower=lower,four_frames=every,
                passed=bool(native and every and lower>0 and (m=='hit' or gain is not None and gain>=.05)))
            if label=='all':
                def effect(x,y):return x-y if m=='hit' else x/y
                b=matrix[indices].mean(1);interval=np.quantile(effect(b[:,0],b[:,2]),[.025,.975]).tolist()
                fv=[effect(s['nearest'][m],s['same'][m]) for s in frames.values()]
                lo,hi=(-.02,.02) if m=='hit' else (.95,1.05)
                eq[m]=dict(estimate=float(effect(matrix[:,0].mean(),matrix[:,2].mean())),interval=interval,frames=fv,passed=bool(native and min(*interval,*fv)>=lo and max(*interval,*fv)<=hi))
    best=float(np.mean([r['oracle_kl'] for r in rows]))
    return dict(targets=len(rows),families=24,native_gate=native,selection_gate=bool(separated),groups=groups,tests=tests,equivalence=eq,totals=totals,
            superiority={m:bool(separated and all(tests.get(l,{}).get(m,{}).get('passed',False) for l in ('all','discordant'))) for m in ('kl','rmse','hit')},
            near_counts={a:sum(r['near']==a for r in rows) for a in ('genus','epithet','neither')},exact_near_ties=sum(len(r['tied_near'])>1 for r in rows),
            oracle_kl=best,nearest_oracle=sum(r['near'] in r['oracle'] for r in rows),genus_oracle=sum('genus' in r['oracle'] for r in rows),
            discordant_wins=sum(r['scores']['nearest']['kl']<r['scores']['genus']['kl'] for r in diff),discordant_losses=sum(r['scores']['nearest']['kl']>r['scores']['genus']['kl'] for r in diff),
            physical_gate='0/24')
