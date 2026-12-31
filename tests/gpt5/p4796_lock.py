from p4796_pairs import *
def define():
    b=read(old/'base/outputs.json');z=np.load(old/'base/nodes38.npz')['z']
    ids=np.array([x['seq']for x in b if x['kind']=='other'and x['at']>=0])
    status=np.array([b[i]['colors'][0]for i in ids])
    rms=np.sqrt((z[ids]**2).mean(0));units={36:{},38:{}}
    for label,g in groups.items():
        units[36][label]=dict(units=g['units'],ctrl=g['ctrl'],fit=g['fit'])
        fit=ids[status==label];d=z[fit].mean(0)-z[ids[status!=label]].mean(0)
        choice=np.argsort(-abs(d))[:32].tolist();ctrl=[]
        for i in choice:
            loss=abs(rms-rms[i]);loss[choice+ctrl]=np.inf;ctrl.append(int(loss.argmin()))
        units[38][label]=dict(units=choice,ctrl=ctrl,fit=fit.tolist())
    return units
def order(q):
    return (-(q['strict']>=2),-bool(q['strict']),-min(q['n'],2),-q['apart'],-q['equal'],q['dist'],q['wrong'])
def freeze():
    verify(R/'seal.json');verified('base');assert not (R/'lock.json').exists();b,p,pairs=pair()
    write(R/'candidates.json',pairs);chosen=[];pool=collections.defaultdict(list)
    for q in pairs:pool[q['root'],q['alias'],q['reverse'],q['common']].append(q)
    for k,v in pool.items():
        take=min(v,key=order)
        if take['n']<2 and (take['common']==1 or take['reverse'] or take['alias']!=1):continue
        if take['reverse'] and (take['common']==1 or take['alias']!=1):continue
        if take['common']==1 and take['alias']!=1:continue
        chosen.append(take)
    rows=[];cases=[];refs=set();route=read(old/'test.json')['route']
    for n,q in enumerate(chosen):
        for j,y in enumerate(q['forms'][:2]):
            for u in range(2):
                sid=y['x'][u];a=b[sid]
                supply={'self':sid,'alias':y['y'][u],'wrong':y['z'][u]}
                refs.update(supply.values())
                arms='natural erase only onlyCtrl alias wrong altControl wrongControl allAlias allWrong'.split()
                if q['common']==0 and not q['reverse'] and q['alias']==1:
                    arms+='cut match minus36 minus38 minusBoth ctrlBoth plus36 plus38 plusBoth plusCtrl noEarly noMiddle noLate noAttention noMLP keepEarly fineEarly fineMid fineLate'.split()
                cases.append(dict(pair=n,visit=j,common=u==q['common'],seq=sid,label=a['colors'][0],expected=a['tokens'][a['at']:],
                                  src=supply,arms=arms,full=len(arms)>10,strict=q['strict']>=2))
                rows.extend(dict(case=len(cases)-1,seq=sid,arm=k)for k in arms)
    seq=[p['seq'][i]+x['tokens'][:max(0,x['at'])]for i,x in enumerate(b)]
    doc=dict(model=p['model'],cases=cases,rows=rows,refs=sorted(refs),route=route,units=define(),pairs=chosen,seq=seq,spans=p['spans'])
    print(len(chosen),len(cases),len(refs),len(rows),sum(x['full']for x in cases),flush=True)
    assert 0<len(rows)<=8500
    check_write(R,10<<30)
    write(R/'test.json',doc)
    write(R/'lock.json',links([R/n for n in ('seal.json','base/done.json','test.json','candidates.json','cross.md')]+[src/('p4796_'+k+'.py')for k in ('pairs','lock','route')]))
if __name__=='__main__':freeze()
