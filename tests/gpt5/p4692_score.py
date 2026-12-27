"""All 55 fixed signed margins. Bootstrap by object or genus, never by colour pair."""
from p4692_effect import *
def pairs(y):
    a,b=np.triu_indices(11,1)
    return y[:,a]-y[:,b]
def score(tag):
    d=verify(tag[0])
    z=np.load(d/'arms.npz')
    p=np.load(d/'forecast.npz')
    lock=read(d/'lock.json')
    assert sha(d/'forecast.npz')==lock['digest'] and lock['code']==sha(ROOT/'tests/gpt5/p4692_predict.py')
    rows=read(B/f'{tag}_new.json')
    n=len(rows)
    idx=np.arange(n)
    valid=np.array([i!=r['cycle']for i,r in enumerate(rows)])
    y=center(z['base'][:n])
    changed=center(z['cycle_full'])
    def errors(real,est):return np.abs(pairs(real-est)).mean(1)
    def stat(v,mask):
        return ci(v[mask],idx[mask]//2)
    out={}
    for mode,real,candidates,mask in [
        ('natural',y,['mean','0','4','8','direct','joint'],idx>=0),
        ('effect',changed-y,['zero','deltaDirect','delta'],valid),
        ('modified',changed,['patchedDirect','patched'],valid)]:
        stats={}
        primary=errors(real,p[candidates[-1]])
        winner=real.argmax(1)
        runnerup=real.argsort(1)[:,-2]
        for key in candidates:
            est=np.zeros_like(real) if key=='zero' else p[key]
            if key!='zero':assert np.allclose(pairs(est),p[key+'_55'])
            gap=errors(real,est)
            rec=dict(mae=stat(gap,mask),vsPrimary=stat(gap-primary,mask),
                     eachFrame=[float(gap[mask&(idx%2==j)].mean())for j in (0,1)])
            if mode!='effect':
                a=est-real
                rec.update(hit=int((est.argmax(1)[mask]==winner[mask]).sum()),n=int(mask.sum()),
                       top2mae=stat(abs(a[idx,winner]-a[idx,runnerup]),mask),
                       order=float(((pairs(est)[mask]*pairs(real)[mask])>0).mean()))
            stats[key]=rec
            print(mode,key,np.round(rec['mae'],4),np.round(rec['vsPrimary'],4),rec.get('hit'))
        out[mode]=stats
    for key,base,swap in [('joint','joint','patched'),('direct','direct','patchedDirect')]:
        out[key]=dict(prompt=flips(y[::2],y[1::2],p[base][::2],p[base][1::2]),
            patch=flips(y[valid],changed[valid],p[base][valid],p[swap][valid]),
            perPrompt=[flips(y[m],changed[m],p[base][m],p[swap][m])for m in [valid&(idx%2==j)for j in (0,1)]])
        print(key,[(k,[a[v] for v in ['n','shift','tp','fp','strict','third','thirdExact']]) for k,a in out[key].items()if k!='perPrompt'])
    out['example']=dict(rows=rows[:2],donor=rows[rows[0]['cycle']],raw=z['base'][:2].tolist(),
           swap=z['cycle_full'][:2].tolist(),forecast=p['joint'][:2].tolist(),modified=p['patched'][:2].tolist())
    write(B/f'{tag}_score.json',out)
def alias():
    lookup={}
    for tag in models:
        d=verify(tag[0])
        z=np.load(d/'arms.npz')
        names=read(B/f'{tag}_names.json')
        target=np.array([v['gold']for v in names])
        y=center(z['base'][np.load(d/'rec.npy')])
        match=np.array([v['matched'] for v in names])
        good=(target==y.argmax(1)).reshape(-1,2).all(1).repeat(2)
        lookup[tag]=(names,match,good,y,center(z['alias_full']),center(z['wrong_full']))
    both=lookup['qwen'][2]&lookup['glm'][2]
    shared=lookup['qwen'][1]&lookup['glm'][1]
    result={}
    for tag,(names,match,good,y,a,b)in lookup.items():
        assert [r['obj']for r in names]==[r['obj']for r in lookup['qwen'][0]]
        genera=np.array([r['group']for r in names])
        version=np.arange(len(y))%2
        before=np.array([r['prior']for r in names])
        wrong=np.array([r['wrong']for r in names])
        sameAnswer=y[wrong].argmax(1)==y.argmax(1)
        own=mse(a-y)
        other=mse(b-y)
        report={}
        for label,mask in dict(all=match|~match,matched=match,latin=match&(version==0),common=match&(version==1),
            prior=match&before,additional=match&~before,agreed=match&sameAnswer,shared=shared,
            qualified=match&both,strict=shared&both&good[wrong],known=match&good).items():
            n=int(mask.sum())
            count=int(len(set(genera[mask])))
            r=dict(n=n,objects=int(mask.reshape(-1,2).any(1).sum()),groups=count)
            if n:
                r.update(own=float(own[mask].mean()),other=float(other[mask].mean()),
                    advantage=ci((other-own)[mask],genera[mask]) if count>=2 else None,
                    wins=int(np.sum((other>own)&mask)),ties=int(np.sum((other==own)&mask)))
            report[label]=r
            if label in ['matched','latin','common','qualified','strict']:print(tag,label,r)
        report.update(dual=int(both.sum()//2),passed=int(good.sum()//2))
        result[tag]=report
    write(B/'alias_score.json',result)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag=='alias':alias()
        else:score(tag)
