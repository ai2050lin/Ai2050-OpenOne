from p4597_cross import *
def get97():
    guard97();dr=valid97('grad1');dt=valid97('cross1')
    s=jsonread(D/'seal.json')
    for k,v in s['inputs'].items():check(ROOT/k,v)
    need(jsonread(dr/'index.json')['end']<=s['time']<jsonread(dt/'index.json')['start'],'order')
    rr,c=panel97()
    need(jsonread(dt/'rows.json')==dict(rows=rr,cases=c),'prompt')
    z=np.load(dt/'measure.npz')
    need(z['arms'].tolist()==arms,'arm order')
    return rr,c,z,np.load(D/'pred.npz'),np.load(dt/'energy.npy').astype(float)
def ratio(g,delta,den):
    x=g.C@delta;y=g.C@den
    return [float(x.mean()/y.mean()),*np.quantile((g.T@x)/(g.T@y),[.025,.975]).tolist()]
def endpoints(g,F0,cut,p,en):
    t0=labels(F0);y=center(F0)
    gold=y[:,[0,3]];err=mse(y[:,[1,2]]-gold)
    tests={};ft={};scores={};forecast={}
    for k in p:
        forecast[k]={}
        for j,h in enumerate('CM'):
            M=mse(p[k][:,j]-t0[:,j])
            forecast[k][h]=dict(mse=g.avg(M),gain=g.compare(M,mse(p['mean'][:,j]-t0[:,j]))['gain'],mom=moments(g,p[k][:,j]-p['mean'][:,j],t0[:,j]-p['mean'][:,j]))
            if k in ['joint','local','direct','mean']:ft[h+k]=g.compare(mse(p['active'][:,j]-t0[:,j]),M)
    holm(ft)
    def stats(key,u):
        r=center(u)
        loss=mse(r[:,[0,3]]-gold)
        res=mse(r[:,[1,2]]-gold)
        hit=lambda v:g.ci((v.argmax(-1)==gold.argmax(-1)).mean(1))
        if key.endswith('64'):
            i=arms.index(key)
            scores[key]=dict(energy=ratio(g,en[i,:,1],en[i,:,0]),damage=ratio(g,loss,err),rescue=ratio(g,err-res,err),
                             clean=hit(r[:,[0,3]]),restored=hit(r[:,[1,2]]),direct=g.avg(loss),remain=g.avg(res))
        else:
            scores[key]=scorearm(F0,u,p['mean'],g)
        return loss,res
    effects={k:stats(k,x)for k,x in zip(arms,cut)}
    for k in arms[1:4]:
        for j,mode in enumerate(['damage','rescue']):
            v=effects['s64'][j];w=effects[k][j]
            d=v-w if j==0 else w-v
            tests[k+mode]=dict(gain=ratio(g,d,err),p=g.compare(v,w)['p'])
    for j,key in enumerate('CM'):
        tests['compress'+key]=g.compare(*[mse(labels(u)[:,j]-t0[:,j])for u in cut[4:6]])
    holm(tests)
    return dict(n=len(F0),families=g.n,forecast=forecast,tests=tests,forecastTests=ft,scores=scores,switch=g.avg(err),
                wrongTop=g.ci((y[:,[1,2]].argmax(-1)==gold.argmax(-1)).mean(1)))
def run97score():
    rr,c,z,p,en=get97()
    a,h=[np.array([x[k]for x in c])for k in 'ab']
    fam=np.array([rr[j]['family']for j in a])
    gold=np.array([r['gold']for r in rr])
    y=z['y40'];top=y.argmax(-1);old=np.load(D96/'test1/local/measure.npz')['y40'].argmax(-1)
    fact=(top[:,0]==gold[a])&(top[:,3]==gold[h])&(top[:,0]!=top[:,3])&(old[:,0]==top[:,0])&(old[:,3]==top[:,3])
    result={}
    for key,mask in [('main',np.arange(330)),('fact',np.flatnonzero(fact[:330]))]:
        if len(mask):
            result[key]=endpoints(Family(fam[mask]),y[mask],z['cut40'][:,mask],{k:p[k][mask]for k in p.files},en[:,mask])
    inds=np.array([x['kind']for x in c])
    u=np.flatnonzero(inds=='true')
    need((inds[u+1]=='wrong').all() and (a[u]==a[u+1]).all(),'alias')
    dist=mse(center(y[:,1])-center(y[:,0]))
    w=Family(fam[u])
    result['aliases']=dict(n=len(u),families=w.n,adv=w.ci(dist[u+1]-dist[u]),flips=[int((top[j,1]!=top[j,0]).sum())for j in [u,u+1]])
    m=inds=='random';g=Family(fam[m]);yy=labels(y[m])
    result['random']=dict(n=int(m.sum()),families=g.n,gains=[g.compare(mse(yy[:,j]-p['active'][m,j]),mse(yy[:,j]-p['mean'][m,j]))['gain']for j in range(2)])
    out=[]
    for i,item in enumerate(c[:330]):
        l,r=rr[a[i]],rr[h[i]]
        s,t1=l['gold'],r['gold']
        x=center(np.stack([y[i],*z['cut40'][:,i]]))
        out.append(dict(id=i,names=[v['text'].split('\n')[2]for v in (l,r)],colors=[HUES[k]for k in (s,t1)],fact=bool(fact[i]),family=fam[i],
            top=[[HUES[k] for k in row]for row in x.argmax(-1)],contrast=(x[:,:,s]-x[:,:,t1]).tolist(),C_M=(labels(x)[:,:,s]-labels(x)[:,:,t1]).tolist(),
            predicted=(p['active'][i,:,s]-p['active'][i,:,t1]).tolist()))
    save(D/'examples.json',out)
    save(D/'result.json',result)
    for k,v in result['main']['tests'].items():print(k,np.round(v['gain'],4),v['pass'])
    print(result['aliases'],result.get('fact',{}).get('n'))
if __name__=='__main__':run97score()
