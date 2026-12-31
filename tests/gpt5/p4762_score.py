"""Freeze-preserving summaries. The discovery sample does not enter the held-out intervals."""
from p4762_panel import *
import json
def ci(x):
    if not len(x):return None
    x=np.asarray(x,dtype=float)
    z=np.random.default_rng(4762).choice(x,(4000,len(x))).mean(1)
    return [float(x.mean()),*np.quantile(z,[.025,.975]).tolist()]
def metrics(scores):
    v={a:scores['lp'][:,j]for j,a in enumerate(A)}
    loss=lambda a:v['clean']-v[a]
    z={a:loss(a)for a in A}
    z.update(necessary=loss('groupOff'),vsControl=loss('groupOff')-loss('groupCtrl'),
        layer=loss('layerOff'),recovery=v['groupOnly']-v['layerOff'],suffAdv=v['groupOnly']-v['ctrlOnly'],
        trioAdv=loss('trioOff')-loss('trioCtrl'),headAdv=loss('routeOff')-loss('routeCtrl'),
        medTrio=v['routeTrio']-v['routeOff'],medTrioAdv=v['routeTrio']-v['routeAlt'],
        medGroup=v['routeGroup']-v['routeOff'],medGroupAdv=v['routeGroup']-v['routeOther'])
    return z
def select(z):
    return (z['necessary']>.1)&(z['vsControl']>0)&(z['layer']>.1)&(z['recovery']>=z['layer']/2)&(z['suffAdv']>0)
def estimate(k):
    d=R/k;f=dict(np.load(d/'scores.npz'));a=read(d/'audit.json')
    doc=read(R/f'{k}.json');c=doc['anchor'];D=doc['model']['blocks']
    tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    token=lambda i:tk.decode([int(i)],skip_special_tokens=False)
    rows=read(R/'rows.json');z=metrics(f);flag=select(z)
    good=np.ones(N,dtype=bool);good[a['topChanges']]=False
    ids=np.arange(T,M);ids=ids[good[ids]]
    assert np.max(abs(z['replay']))<1e-4
    p={n:ci(v[ids]) for n,v in z.items()}
    positive=lambda *args:all(p[key][1]>0 for key in args)
    node=positive('necessary','vsControl')
    layer=positive('layer')
    enough=positive('recovery','suffAdv')and layer and p['recovery'][0]>=.5*p['layer'][0]
    t3=np.load(d/f'B{D-6}.npz')
    a0=A.index('routeOff')
    def change(x):return float(np.abs(x[0,ids]-x[a0,ids]).mean())
    g=read(d/'communities.json')['group']
    movement=[change(np.load(d/f'B{j}.npz')['community'])for j in g]
    upstream=positive('routeOff','headAdv')
    verdict=dict(communityNecessary=node,layerNecessary=layer,conditionalSufficiency=enough,allThree=node and enough,
      trio=positive('trioOff','trioAdv'),head=upstream,
      headTrio=upstream and change(t3['z'])>0 and positive('medTrio','medTrioAdv'),
      headGroup=upstream and max(movement)>0 and positive('medGroup','medGroupAdv'))
    result=dict(n=len(ids),ci=p,verdict=verdict,covered=ids[flag[ids]].tolist(),
        match=int((f['target'][ids]==f['reference'][ids]).sum()),
        moves={n:change(t3[n])for n in ['gate','up','z']},communityShift=movement,byPanel={})
    panels={'validation':ids,**{a:np.array([i for i,r in enumerate(rows)if r['task']==a and good[i]])for a in [*tasks,'poly']}}
    for tag,idx in panels.items():
        table={}
        for j,b in enumerate(A):
            miss=f['ids'][idx,0,0]!=f['ids'][idx,j,0]
            old=f['ids'][idx,0,0]==f['reference'][idx]
            now=f['ids'][idx,j,0]==f['reference'][idx]
            table[b]=dict(loss=float(z[b][idx].mean()),kl=float(f['kl'][idx,j].mean()),flips=int(miss.sum()),
               refLost=int((old&~now).sum())if tag=='validation'else None,refGain=int((~old&now).sum())if tag=='validation'else None)
        result['byPanel'][tag]=dict(n=len(idx),covered=int(flag[idx].sum()),arms=table)
    with (R/f'{k}_cases.jsonl').open('w',encoding='utf8')as out:
        for i,r in enumerate(rows):
            rec=dict(model=k,row=i,source=r,reference=token(f['reference'][i])if i<M else None,eligible=bool(good[i]),covered=bool(good[i]and flag[i]),
                arms={b:[int(f['ids'][i,j,0]),token(f['ids'][i,j,0]),float(f['lp'][i,j]),float(f['kl'][i,j])]for j,b in enumerate(A)})
            out.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n')
    write(R/f'{k}_results.json',result)
    print(k,len(ids),len(result['covered']),verdict)
    print({key:np.round(p[key],4).tolist()for key in ['necessary','vsControl','layer','recovery','suffAdv','medTrio','medGroup']})
    return result
if __name__=='__main__':
    if len(sys.argv)>1:estimate(sys.argv[1])
    else:
        write(R/'conclusion.json',{k:estimate(k)for k in MODELS})
        with (R/'case_results.jsonl').open('wb')as out:
            for k in MODELS:out.write((R/f'{k}_cases.jsonl').read_bytes())
        with (R/'case_results.jsonl').open('rb') as f:
            for k in MODELS:
                tmp=R/f'{k}_cases.jsonl'
                assert f.read(tmp.stat().st_size)==tmp.read_bytes()
                tmp.unlink()
            assert not f.read()
