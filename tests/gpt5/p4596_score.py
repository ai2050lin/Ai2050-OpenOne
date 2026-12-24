"""Compare sealed C and M forecasts and states intervened at hs20."""
from p4596_generate import *
from p4596_cut import ranks
def get96(tag='test1'):
    guard96();dr=valid96('dev1');dt=valid96(tag)
    docs=jsonread(D/'seal.json')
    for k,v in docs['inputs'].items():check(ROOT/k,v)
    need(jsonread(dr/'index.json')['end']<=docs['time']<jsonread(dt/'index.json')['start'],'time')
    rr,n,d,ct=pairs()
    for key,path in [('dev',dr),('test',dt)]:
        m=jsonread(path/'rows.json')
        need((m['rows'],m['cases'])==panel96(key),'material')
    z=np.load(dt/'measure.npz');need(z['ranks'].tolist()==ranks,'arms')
    p=np.load(D/'pred.npz')
    tg=labels(z['y40'])
    return dr,dt,rr,n,d,ct,z,p,tg
def moments(g,p,y):
    def dot(u,v):return g.avg((u*v).mean(1))
    a,b=dot(p,p),dot(y,y)
    return dict(cos=dot(p,y)/np.sqrt(a*b)if a>1e-16 and b>1e-16 else None,ratio=float(np.sqrt(a/b)) if b else None)
def metric(g,v,top=False):
    # Simultaneous lower across four trained ranks and three criteria.
    boot=g.T@(g.C@v)
    return dict(ci=g.ci(v),lower=float(np.quantile(boot,.05/12)))
def metricGain(g,a,b):
    gain=1-(g.T@(g.C@a))/(g.T@(g.C@b)).clip(min=1e-14)
    return dict(ci=g.compare(a,b)['gain'],lower=float(np.quantile(gain,.05/12)))
def scorearm(Y,Z,base,g):
    y=labels(Y);p=labels(Z)
    v={s:metricGain(g,mse(y[:,j]-p[:,j]),mse(y[:,j]-base[:,j])) for j,s in enumerate('CM')}
    v['top']=metric(g,(Y.argmax(-1)==Z.argmax(-1)).mean(1))
    v['natural']=g.avg((Y[:,[0,3]].argmax(-1)==Z[:,[0,3]].argmax(-1)).mean(1))
    v['mixed']=g.avg((Y[:,[1,2]].argmax(-1)==Z[:,[1,2]].argmax(-1)).mean(1))
    v['I']=metricGain(g,mse(inter(center(Y))-inter(center(Z))),mse(inter(center(Y))))
    v['pass']=bool(min(v[s]['ci'][1]for s in ['C','M','top'])>=.9)
    v['simul']=bool(min(v[s]['lower']for s in ['C','M','top'])>=.9)
    return v
def latents(E,rr,nd,dr,dt):
    i,j=pos(rr)
    out={}
    for l in [8,20]:
        train=raw(dr,l);test=raw(dt,l);pred=np.load(D/f'h{l}pred.npy',mmap_mode='r')
        need(test.shape==pred.shape and len(E)==len(train)+len(test),'shape')
        diff0=train-E[:len(train)]
        diff1=test-E[len(train):]
        baseline=np.empty_like(test)
        for role in np.unique(j):
            baseline[j[len(train):]==role]=diff0[j[:len(train)]==role].mean(0)
        num=mse(pred-test).astype(float);den=mse(diff1-baseline).astype(float)
        f=np.array([r['family']for r in rr[nd:]])
        row=i[len(train):]-nd;role=j[len(train):]
        ans={}
        for key,flag in [('name',role<11),('question',role>=11),('tail',role==np.array([r['end']-6 for r in rr[nd:]])[row]),('early',role<np.array([r['end']-6 for r in rr[nd:]])[row])]:
            group=Family(f[row[flag]])
            ans[key]=dict(n=int(flag.sum()),added=group.compare(num[flag],den[flag])['gain'],raw=1-group.avg(num[flag])/group.avg(mse(test[flag])))
        out[str(l)]=ans
    return out
def run(tag='test1'):
    dr,dt,rr,n,d,ct,z,p,y=get96(tag)
    fg=np.array([rr[n+a['a']]['family']for a in ct])
    kinds=np.array([a['kind']for a in ct])
    a,v=[np.array([r[w]for r in ct])for w in 'ab']
    gold=np.array([r['gold']for r in rr[n:]])
    nl=np.array([r['end']-5 for r in rr[n:]])
    old=np.load(D95/'test1/local/trace.npz')['y40'][:len(ct),:4].argmax(-1)
    top=z['y40'].argmax(-1)
    stable=(top[:,0]!=top[:,3])&(top[:,0]==old[:,0])&(top[:,3]==old[:,3])
    fact=stable&(top[:,0]==gold[a])&(top[:,3]==gold[v])
    main=kinds=='color'
    masks=dict(main=main,random=kinds=='random',aliases=(kinds=='true')|(kinds=='wrong'),stable=main&stable,fact=main&fact)
    analyses={};comp={}
    for name,mask in masks.items():
        if not mask.any():continue
        g=Family(fg[mask]);Y=y[mask]
        rec={};tests={}
        for k in p.files:
            err=mse
            rec[k]={}
            for l,what in enumerate('CM'):
                e=err(Y[:,l]-p[k][mask,l])
                de=err(Y[:,l]-p['mean'][mask,l])
                rec[k][what]=dict(mse=g.avg(e),gain=g.compare(e,de)['gain'],rel=moments(g,p[k][mask,l]-p['mean'][mask,l],Y[:,l]-p['mean'][mask,l]))
                if k not in ('rec20','rec8'):tests[what+k]=g.compare(err(Y[:,l]-p['rec20'][mask,l]),e)
        holm(tests)
        u=top[mask];t1=int((u[:,0]==u[:,1]).sum()+(u[:,3]==u[:,2]).sum());t2=int((u[:,0]==u[:,2]).sum()+(u[:,3]==u[:,1]).sum())
        analyses[name]=dict(n=int(mask.sum()),families=g.n,methods=rec,tests=tests,followQ=t1,followM=t2)
        if name in ['main','stable','fact']:
            m=mask[main];X=z['y40'][mask]
            comp[name]={k:scorearm(X,r[m],p['mean'][mask],g)for k,r in zip(ranks[1:],z['cut40'])}
    g=Family(fg[main]);Y=y[main]
    stats={}
    for l in stages:
        G=field(np.concatenate([raw(dr,l),raw(dt,l)]),rr,n)
        est,tune=solve96(G,rr,n,d,ct,truth())
        stats[str(l)]={k:g.compare(mse(est[main,j]-Y[:,j]),mse(p['mean'][main,j]-Y[:,j]))['gain']for j,k in enumerate('CM')}
        print('seen',l,stats[str(l)],flush=True)
    sums=np.load(dt/'energy.npy').sum(1)
    energies={k:(1-sums[i,:,0]/sums[i,:,1]).tolist()for i,k in enumerate(ranks)}
    candidates=ranks[1:5];suffix=comp['main']
    smallest={u:next((k for i,k in enumerate(candidates) if all(suffix[h][u]for h in candidates[i:])),'5120 reference')for u in ['pass','simul']}
    payload=dict(score=analyses,intervention=comp,actualState=stats,minimum=smallest,energy=energies,
                 reconstruction=latents(emb(dr,rr),rr,n,dr,dt),replay=z['checkpoints'].tolist(),
                 q=cross_examples(rr[n:],ct,top,z,p,fact),groupSizes=dict(Counter(fg[main].tolist())))
    save(D/'result.json',payload)
    print('minimum',smallest,'replay',payload['replay'])
def cross_examples(rows,ct,top,z,p,fact):
    out=[]
    for i,c in enumerate(ct[:330]):
        x,y=rows[c['a']],rows[c['b']]
        s=x['gold'];t0=y['gold']
        choose=lambda x:x[...,s]-x[...,t0]
        out.append(dict(id=i,A=x['id'],B=y['id'],a=x['text'].split('\n')[2],b=y['text'].split('\n')[2],valid=bool(fact[i]),pair=[HUES[s],HUES[t0]],real=choose(labels(z['y40'][i:i+1])[0]).tolist(),est=choose(p['rec20'][i]).tolist(),tops=[[HUES[s]for s in u]for u in [top[i],*z['cut40'][:,i].argmax(-1)]]))
    return out
if __name__=='__main__':run()
