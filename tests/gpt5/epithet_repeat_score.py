"""Family-weighted evaluation for cross-phrasing signed contrasts."""
import numpy as np

def score(a,b):
    d=b-a
    loss=float(np.sqrt(np.mean(d*d)));norm=float(np.linalg.norm(a));den=norm*float(np.linalg.norm(b))
    j=int(abs(d).argmax())
    return dict(rmse=loss,relative=float(loss*np.sqrt(len(a))/norm) if norm else None,
        cosine=float(a@b/den) if den else None,worst=j,actual=float(a[j]),forecast=float(b[j]))

def group(rows):
    families=sorted({v['family'] for v in rows});out=dict(n=len(rows),families=len(families),frames=sorted({r['frame'] for r in rows}),methods={})
    if not rows:return out
    for method in rows[0]['scores']:
        out['methods'][method]={}
        for metric in ('rmse','relative','cosine'):
            means=[]
            for f in families:
                val=[r['scores'][method][metric] for r in rows if r['family']==f and r['scores'][method][metric] is not None]
                if val:means.append(np.mean(val))
            out['methods'][method][metric]=float(np.mean(means)) if means else None
    return out

def comparison(rows,other,alpha):
    fam=sorted({r['family'] for r in rows})
    if not fam:return None
    own=[];peer=[]
    for f in fam:
        chosen=[r for r in rows if r['family']==f]
        own.append(np.mean([r['scores']['own_scaled']['rmse'] for r in chosen]))
        peer.append(np.mean([r['scores'][other]['rmse'] for r in chosen]))
    d=np.subtract(peer,own);idx=np.random.default_rng(3234).integers(len(fam),size=(10000,len(fam)))
    return dict(relative=float(d.mean()/np.mean(peer)),lower=float(np.quantile(d[idx].mean(1),alpha)),mean=float(d.mean()))

def evaluate(edges,interaction):
    held=[e for e in edges if e['is_held']]
    subs={'all':held,'donors_match':[r for r in held if r['donors_match']],'strict':[r for r in held if r['strict_match']],
          'strict_changed':[r for r in held if r['strict_match'] and r['changes']],
          'change':[r for r in held if r['changes']],'same_word':[r for r in held if not r['changes']],
          'both_correct':[r for r in held if all(r['correct'])],'either_wrong':[r for r in held if not all(r['correct'])]}
    for frame in (2,3,4,5):subs['F'+str(frame+1)]=[r for r in held if r['frame']==frame]
    groups={k:group(v) for k,v in subs.items()}
    comps={k:comparison(held,k,.025) for k in ('zero','peer_scaled')};strict=comparison(subs['strict'],'peer_scaled',.05)
    raw_halves=[group([e for e in held if e['frame'] in frames])['methods'] for frames in [(2,3),(4,5)]]
    gate=all(v['relative']>=.05 and v['lower']>0 for v in comps.values()) and all(g['own']['rmse']<g['peer']['rmse'] for g in raw_halves)
    for i in (3,4,5,6):
        g=groups['F'+str(i)];m=g['methods'];gate=gate and g['families']>=20 and all(m['own_scaled']['rmse']<m[k]['rmse'] for k in comps)
    sg=groups['strict']
    strict_gate=bool(strict and sg['n']>=24 and sg['families']>=12 and len(sg['frames'])>=3 and strict['relative']>=.05 and strict['lower']>0)
    physical=[e for e in held if all(e['correct']) and all(x=='corroborated' for x in e['grades']) and e['references'][0]!=e['references'][1]]
    return dict(groups=groups,comparisons=comps,strict_comparison=strict,primary_gate=bool(gate),strict_gate=strict_gate,
        changed_matched_capacity=groups['strict_changed']['families']>=8,interactions=group(interaction),
        interaction_vs_zero=comparison(interaction,'zero',.05),physical_families=len({r['family'] for r in physical}),physical_edges=len(physical))
