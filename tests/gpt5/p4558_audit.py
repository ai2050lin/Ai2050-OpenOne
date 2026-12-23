"""P4558 independent formula checks from same-host raw arrays. No new inference."""
from p4558_base import *
from p4558_materials import old53
def run():
    prev();bank,prevscore=old53()
    tags='materials joint measure depth donors owner direction forecast third names'.split()
    success={k:verify(k)for k in tags};checks=Counter();times={}
    def eq(a,b,k):
        require(np.allclose(np.asarray(a,float),b,atol=1e-8,rtol=2e-8),k+str(a)[:45]+' vs '+str(b)[:45]);checks[k]+=1
    fail=D/'specific'/'local';ix=read(fail/'index.json')
    require(ix['state']=='failed'and 'split()'in ix['error']and ix['files']==files(fail)and
        ix['plan']==sha(fail.parent/'offline_plan.json')and sha(fail/'index.json')==read(D/'owner/offline_plan.json')['design']['failed'],'failed')
    for k in tags+['specific']:
        p=read(D/k/'offline_plan.json');env=p['environment']
        require(p['receipt']is None and p['phase']==4558 and p['offline']and not any(env[j]for j in ['archive','query','weight_change'])and all(success[j]==h for j,h in p['dependencies'].items()),'plan')
        if p['design'].get('cuda'):
            d=D/k/'local';lines=(d/'output.log').read_text('utf8').splitlines()
            require('saving'in lines[-1]and sum(' B'in l for l in lines)==40 and read(d/'runtime.json')['plan']==sha(d.parent/'offline_plan.json'),'log')
            times[k]={key:max(float(z.split(key+'=')[1].split()[0])for z in lines)for key in ['peak_MiB','elapsed_s','shared_MiB']}
            x=field(k);require(all(np.isfinite(x[v]).all()for v in x),'finite')
            if 'replay'in x:require(not x['replay'].any(),'suffix')
    mat=doc();sub=mat['subjects'];pairs=mat['pairs'];don=read(D/'materials/local/pairs.json')
    frames0=frames()
    for item in don:
        i,j=item['ids'];require(i<j and sub[i]['genus']==sub[j]['genus']and item['same']==(sub[i]['gold']==sub[j]['gold']),'pair')
        for q in range(4):eq(frames0[i*4+q]['pos'],frames0[j*4+q]['pos'],'length')
    def weights(r,entries,keep):
        ids=np.array([v['part']==r['panel']and(r['kind']=='all'or v['same']==(r['kind']=='same'))for v in entries])&keep
        if int(r['families'])<4:return ids/ids.sum()
        counts=Counter(r['genus']for r,z in zip(entries,ids)if z)
        return np.array([1/(len(counts)*counts[r['genus']])if z else 0 for r,z in zip(entries,ids)])
    def version(r):return {'both':[0,1],'common':[0],'scientific':[1]}[r['form']]
    raw=field('joint')['score']
    require(np.array_equal(raw[...,0,:],p56.field('focus')['score'][...,0,:]),'F')
    ids=np.array([r['ids']for r in pairs]);own=np.array([r['ids']for r in don])
    diff=(raw[...,[1,9],:]!=raw[...,[2,10],:]).any((1,2,3,4))
    x=raw[...,:11].astype(float);d=x[ids[:,0]]-x[ids[:,1]]
    def var(z,sl):return np.var(z[:,:,sl],axis=-1).mean((1,2))
    arms=read(D/'joint/offline_plan.json')['design']['arms']
    for r in table('measure','paths'):
        m=weights(r,pairs,~diff[ids].any(1)if r['sample']=='clean'else True)
        z,u=(1,9)if r['direction']=='CtoR'else(9,1)
        s=version(r);j=z+arms.index(r['arm'])
        def cost(a,b):return m@var(d[:,:,:,a]-d[:,:,:,b],s)
        eq(r['route'],1-cost(j,u)/cost(z,u),'joint')
        eq(r['natural'],1-cost(j,0)/cost(1,0),'natural')
    for r in table('measure','context'):
        m=weights(r,pairs,~diff[ids].any(1)if r['sample']=='clean'else True)
        h=d[:,:,:,9]-d[:,:,:,1];q=d[:,:,:,16]-d[:,:,:,8];sl=version(r)
        eq(r['focus'],1-m@var(q-h[:,::-1],sl)/(m@var(h-h[:,::-1],sl)),'query')
    arms=read(D/'donors/offline_plan.json')['design']['arms']
    donfield=field('donors')
    require(np.array_equal(raw[...,[1,9],:],donfield['reference']),'CR')
    pred=donfield['score'][...,:11].astype(float)
    ref=x[own];plain=np.array([e['plain']for e in don]);safe=~diff[own].any(1)
    dd=donfield['dose'];require(np.allclose(dd[...,1:2],dd[...,2:],atol=1.e-6,rtol=2.e-5),'dose')
    def view(q,mode):
        if mode=='contrast':return q[:,0:1]-q[:,1:2]
        if mode=='mean':return .5*(q[:,0:1]+q[:,1:2])
        return q
    def cost(j,mode,s,t):
        r=pred[...,j,:]-ref[...,t,:]
        return np.var(view(r,mode)[:,:,:,s],axis=-1).mean((1,2,3))
    for k,fn in [('owner','results'),('direction','components')]:
        for r in table(k,fn):
            j=arms.index(r['arm']);s=version(r)
            mode=r.get('mode',r.get('component'));sample=r.get('sample','all')
            m=weights(r,don,{'all':True,'plain':plain,'clean':plain&safe}[sample])
            def err(j,t):return m@cost(j,mode,s,t)
            eq(r['G'],1-err(j,9)/err(0,9),k)
            if k=='owner':
                eq(r['natural'],1-err(j,0)/err(0,0),'donorF')
                if j==3:eq(r['aliasAdv'],(err(4,9)-err(3,9))/err(0,9),'alias')
    z=field('forecast','forecast')
    for r in table('forecast','performance'):
        y=z[r['donor']+'Target'];h=z[r['donor']+r['method']]
        eq(r['mse'],weights(r,don,True)@((h-y)**2),'forecast')
    arr=field('third');scores=arr['score'][...,:11];gold=np.array([v['gold']for v in bank])
    require(np.array_equal(arr['edges'].T,np.argwhere(np.equal.outer([v['genus']for v in bank],[v['genus']for v in bank]))),'edges')
    def correct(x):return ((x==x.max(-1,keepdims=True)).sum(-1)==1)&(x.argmax(-1)==gold[:,None,None])
    prevok=correct(prevscore[...,:11]).all((1,2))
    arms=read(D/'third/offline_plan.json')['design']['arms']
    for r in table('names','behavior'):
        if r['sample']!='all':continue
        ok=correct(scores[...,arms.index(r['arm']),:])
        eq([r['correct'],r['six'],r['all12']],[ok.sum(),ok.all((1,2)).sum(),(ok.all((1,2))&prevok).sum()],'behavior')
    labels=field('names','scores')
    for r in table('names','results'):
        keep=labels[r['sample']];a=labels['a'][keep];j=arms.index(r['arm']);k=int(r['form']=='history')
        h=labels['h'+r['level']][j,k][keep];yes=np.where(abs(h)<1e-11,.5,h>0).mean(-1)
        gs=np.array([bank[i]['genus']for i in a])
        val=np.mean([yes[gs==g].mean()for g in np.unique(gs)])if int(r['families'])>=4 else yes.mean()
        eq(r['hit'],val,'third')
    out=dict(phase=4558,parent=PREV,success=success,code={p.name:sha(p)for p in sorted(HERE.glob('p4558_*.py'))},tests=dict(checks),runtime=times,offline=True,archived=False,independentNode=False,failed={'specific':sha(fail/'index.json')})
    dest=D/'final.json'
    if dest.exists():require(read(dest)==out,'identical')
    else:check_write(D,2**20);save(dest,out)
    print(sum(checks.values()),checks,times,sha(dest))
if __name__=='__main__':run()
