"""Paired intervention contrasts per independent group. No tuning."""
from p4708_predict import *
import json
boot=np.vstack([np.ones(32),np.random.default_rng(4708).multinomial(32,np.ones(32)/32,4000)])
def total(x):
    return boot@np.asarray(x,dtype=float).reshape(32,-1).sum(1)
def ci(x):
    if not np.isfinite(x[0]):return None
    y=x[1:][np.isfinite(x[1:])]
    return [float(x[0]),*map(float,np.quantile(y,[.025,.975]))]if len(y)>3900 else [float(x[0]),None,None]
def div(x,y):
    return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y!=0)
def counts(t):
    return [int(t.sum()),int(t.reshape(32,-1).any(1).sum())]
def pair(doc,cal,tri):
    rows=doc['near'if tri else 'binary']
    col=np.array([cal[r['g'],r['order'][r['slot']] if tri else (0 if r['chosen'] else 2)]for r in rows])
    return col,col[rotate(len(rows))]
def assess(tag):
    root=R/tag[0];doc=read(R/f'{tag}.json')
    z=dict(np.load(root/'endpoints.npz'))
    cal=np.load(root/'cal.npy').argmax(1).reshape(32,3)
    out={}
    for tri in [True,False]:
        mode='near'if tri else 'binary'
        y=out[mode]={}
        a,b=pair(doc,cal,tri);n=len(a);ix=np.arange(n)
        group=ix//(3 if tri else 2);ii=ix+(256 if tri else 0)
        same=a==b;valid=~same
        choices=z['base'][ii].argmax(1)
        def net(h):return (h==a)*1.-(h==b)*1.
        def score(h):return h[ix,a].astype(float)-h[ix,b]
        def avg(v,m=valid):return div(total(m*v),total(m))
        y['valid']=counts(valid);y['same']=counts(same)
        y['netHit']=ci(avg(net(choices)))
        y['margin']=ci(avg(score(z['base'][ii])))
        if tri:
            sep=np.repeat([len(set(x))==3 for x in a.reshape(-1,3)],3)
            eligible=np.repeat((z['exact'].argmax(1)==a).reshape(-1,3).all(1),3)&sep
            y['separate']=counts(sep)
            for k,w in [('exact',z['exact'].argmax(1)),('near',choices),('null',z['null'].argmax(1))]:
                ok=np.repeat((w==a).reshape(-1,3).all(1),3)&sep
                y[k+'Check']=dict(net=ci(avg(net(w))),complete=int(ok.sum()/3),passedBoth=int((ok&eligible).sum()/3))
        else:eligible=np.repeat((choices==a).reshape(-1,2).all(1),2)&valid
        y['screened']=counts(eligible)
        for l in ['8','14']:
            g=np.load(root/f'geometry{l}.npz')
            prefix='three'if tri else 'binary'
            def power(k):return np.sum(g[prefix+k].astype(float)**2,1)
            y[l]=dict(energy=ci(div(total(power('p')),total(power('d')))))
            geom=power('p')/power('d')
            y[l]['median']=float(np.median(geom))
            for label,mask in [('all',valid),('screen',eligible)]:
                if not mask.any():continue
                block=y[l][label]={}
                results={};masks='obckvm'if l=='14'else 'obc'
                for cond in masks:
                    v={k:z[l+cond+k][ii]for k in ('0PRFNZ'if cond=='o'else '0PRF')}
                    margins={k:score(q)for k,q in v.items()}
                    win={k:q.argmax(1)for k,q in v.items()}
                    m0=margins['0']
                    p,r,f=[m0-margins[k]for k in 'PRF']
                    inter=f-p-r
                    terms=dict(start=m0,after=margins['F'],P=p,R=r,F=f,I=inter,SP=p+inter/2,SR=r+inter/2,RP=r-p)
                    terms.update({k+'hitLoss':net(win['0'])-net(win[k])for k in 'PRF'})
                    terms.update({k+'flip':win[k]!=win['0'] for k in 'PRF'})
                    terms['Fopposite']=(win['F']==b)&(win['0']==a)
                    if cond=='o':
                        terms.update(PN=margins['N']-margins['P'],RZ=margins['Z']-margins['R'])
                        y[l]['sameStable']={k:[int(((q==a)&same&(choices==a)).sum()),int((same&(choices==a)).sum())]for k,q in win.items()}
                    results[cond]={k:avg(x,mask)for k,x in terms.items()}
                    block[cond]={k:ci(x)for k,x in results[cond].items()}
                def diff(k):
                    dat={s:t[k]for s,t in results.items()}
                    p={x+'-'+u:dat[x]-dat[u]for x,u in [('b','o'),('c','o'),('b','c')]}
                    if l=='14':
                        for x in 'kvm':p[x+'-o']=dat[x]-dat['o']
                        p['kvI']=dat['m']-dat['v']-dat['k']+dat['o']
                    return {k:ci(x)for k,x in p.items()}
                block['delta']={k:diff(k)for k in ['start','after','P','R','F','I','SP','SR','FhitLoss']}
                def pos(a):return a is not None and a[1]is not None and a[1]>0
                ok=pos(ci(avg(net(choices),mask)))and pos(block['o']['F'])
                block['eligible']=ok
                block['dominant']=ok and pos(block['o']['RP'])and pos(block['o']['RZ'])
                block['compensation']=bool(ok and l=='14'and all(pos(block['delta']['F'][k])for k in ['b-o','b-c','m-o']))
            t0=y[l]['all']
            print(tag,mode,l,'valid',y['valid'],'screen',y['screened'],'base',round(y['netHit'][0],3),'energy',round(y[l]['energy'][0],5),*[round(t0['o'][k][0],4) for k in ('P','R','I','F','PN','RZ')],t0['dominant'],t0['compensation'])
    with (R/f'{tag}_cases.jsonl').open('w',encoding='utf8')as f:
        for i,row in enumerate(doc['binary']+doc['near']):
            print(json.dumps(dict(i=i,tag=tag,group=row['g'],text=row['text'],slot=row['slot'],winners={k:colors[x[i].argmax()]for k,x in z.items()if k not in ['null','exact']})),file=f)
    write(R/f'{tag}_causal.json',out)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:assess(tag)
