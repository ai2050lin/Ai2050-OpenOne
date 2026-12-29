"""Examine the extra, source-screened alias panel alone and in an explicitly exploratory pool."""
from p4720_pairs import *
from p4717_predict import response
from p4720_panel import R

ex=R/'extension'
def comparison(a,panel,offset):
    ps=panel['plants'];n=len(ps)
    keys=[t['obj'] for t in ps]
    gt=np.array([t['gold'][0] for t in ps]);q=a['behavior'].argmax(-1)
    h=np.stack([q[n*4:].reshape(2,n),q[:4*n:2].reshape(2,n)])
    ok=(h==gt).all((0,1));fixed=(h==h[0,0]).all((0,1))
    w=response(a['plant'])-response(a['common'][offset:offset+12])[:,:,None,None]
    x,y=w[:,:,0],w[:,:,1]
    ab=np.array([[keys.index(i) for i in z['ab']]for z in panel['edges']])
    l,j=ab.T
    match=(cos(x[:,:,l],y[:,:,l])+cos(x[:,:,j],y[:,:,j]))/2
    wrong=(cos(x[:,:,l],y[:,:,j])+cos(x[:,:,j],y[:,:,l]))/2
    diff=cos(x[:,:,l]-x[:,:,j],y[:,:,l]-y[:,:,j])
    return dict(stable=ok,allFour=fixed,truth=gt,choices=h,ok=ok[l]&ok[j],metrics=np.stack([match,wrong,match-wrong,diff],-1).mean(1),w=w)
def collapsed(es,z,mask):
    keep=np.flatnonzero(mask)
    if not len(keep):return dict(count=0,independent=0,genus=0)
    gen=np.array([es[i]['genus']for i in keep])
    idx=[];used=set()
    for i in sorted(keep,key=lambda i:(not es[i]['clean'],sum(es[i]['gap']),i)):
        if used.intersection(es[i]['ab']):continue
        idx.append(int(i));used.update(es[i]['ab'])
    res=dict(count=len(keep),genus=len(set(gen)),independent=len(idx),chosen=idx,passSize=len(idx)>=20 and len(set(gen))>=10)
    for num,key in enumerate(['match','wrong','adv','contrast']):
        a=group(z[:,keep,num],gen)
        res[key]=ci(joint(a))
    return res
def run():
    old.verify(ex/'seal.json')
    more=read(ex/'roster.json');es=edges+more['edges'];ps=plants+more['plants']
    every={};flags={};package={}
    all1=np.arange(len(es))<len(edges);all2=~all1
    for tag in MODELS:
        p=ex/'test'/tag[0]
        if not (p/'done.json').exists():continue
        for path in (p,R/'validate'/tag[0]):
            for f,h in read(path/'done.json').items():assert sha(path/f)==h
        assert max(read(p/'audit.json').values())<.005 and read(p/'plan.json')['seal']==sha(ex/'seal.json')
        b=np.load(p/'test.npz')
        assert np.max(np.abs(b['replay'][::-1].transpose(1,2,0,3)-b['natural']))<.005
        a=np.load(R/'basis'/tag[0]/'test.npz');z=np.load(R/'validate'/tag[0]/'test.npz')
        main=comparison(dict(behavior=a['behavior'],plant=z['plant'],common=z['common']),meta,80)
        sub=comparison(b,more,0)
        ok=np.r_[main['ok'],sub['ok']]
        values=np.concatenate([main['metrics'],sub['metrics']],axis=1)
        every[tag]=values;flags[tag]=ok
        sets=dict(extra=all2,extraClean=all2&[e['clean']for e in es],extraEqual=all2&[e['gap'][1]==0 for e in es],
            extraStrong=np.array([e.get('strong',False) for e in es]),extraStrict=all2&ok,allStrict=ok,allIndependentStrict=ok.copy())
        sets['allIndependentStrict'][:]=False
        sets['allIndependentStrict'][collapsed(es,values,ok).get('chosen',[])]=True
        report={k:collapsed(es,values,flag)for k,flag in sets.items()}
        for unit,d in [('main',main),('more',sub)]:
            report[unit]=dict(count=len(d['truth']),consistent=int(d['allFour'].sum()),stable=int(d['stable'].sum()),singleCounts=(d['choices']==d['truth']).sum(2).tolist(),
                majority=int(max(collections.Counter(d['truth']).values())),stableColors=collections.Counter(colors[x]for x in d['truth'][d['stable']]))
        ix,iy=np.triu_indices(11,1)
        y=sub['w'];f=(y[...,ix]-y[...,iy])/np.sqrt(11)
        ab=np.array([[next(j for j,p in enumerate(more['plants'])if p['obj']==i)for i in e['ab']]for e in more['edges']])
        evals=[]
        for i,j in ab:
            evals.append(.5*(cos(f[:,:,0,i],f[:,:,1,i])+cos(f[:,:,0,j],f[:,:,1,j])-cos(f[:,:,0,i],f[:,:,1,j])-cos(f[:,:,0,j],f[:,:,1,i])).mean())
        val=group(np.array(evals)[None],np.array([e['genus']for e in more['edges']])).mean()
        report['check55']=abs(val-report['extra']['adv'][0]);assert report['check55']<1.e-6
        package[tag]=report
    if not flags:return
    jointsets={}
    for n in range(1,len(flags)+1):
        for keys in itertools.combinations(flags,n):
            mask=np.stack([flags[k]for k in keys]).all(0)
            jointsets['+'.join(keys)]={k:collapsed(es,every[keys[0]],mask&v)for k,v in [('main',all1),('more',all2),('pool',all1|all2)]}
            for v in jointsets['+'.join(keys)].values():
                for i in ['match','wrong','adv','contrast']:v.pop(i,None)
    result=dict(model=package,overlap=jointsets)
    dest=ex/'summary.json' if len(flags)==3 else ex/('interim_'+str(len(flags))+'.json')
    if len(flags)==3:
        write(dest,result)
        with (ex/'all_pairs.csv').open('w',encoding='utf-8-sig',newline='')as ff:
            w=csv.writer(ff);w.writerow(['panel','genus','species','alias','other','wrong','color','equalAliasTokens','noTrigram',*flags.keys(),*[k+'Adv'for k in flags]])
            ix={x['obj']:x for x in ps}
            for i,e in enumerate(es):
                l,j=[ix[k]for k in e['ab']]
                w.writerow(['main'if all1[i]else 'extra',e['genus'],*l['names'],*j['names'],colors[l['gold'][0]],not e['gap'][1],e['clean'],*[int(x[i])for x in flags.values()],*[x[:,i,2].mean()for x in every.values()]])
    for k,t in package.items():print(k,t['more'],t['extraStrict']['independent'],t['allStrict']['independent'],t['extra']['adv'],t['allStrict'].get('adv'))
    print(jointsets['+'.join(flags)])
if __name__=='__main__':run()
