from p4596_refine import *
def more(dr,dt,rr,n,dev,ct,z,p,y):
    out={};ans=jsonread(D/'result.json')
    fg=np.array([rr[n+s['a']]['family']for s in ct])
    g=Family(fg[:330])
    def gain(labels0):return [g.compare(mse(labels0[:330,j]-y[:330,j]),mse(p['mean'][:330,j]-y[:330,j]))['gain']for j in range(2)]
    prior=np.load(D95/'test1/local/trace.npz')['y40'][:,:4]
    for i,arr in enumerate(np.split(prior,2,axis=0)):
        out['old'+str(i)]=dict(gain=gain(labels(arr)),top=g.avg((arr[:330].argmax(-1)==z['y40'][:330].argmax(-1)).mean(1)))
    ga,gb=[np.array([rr[n+s[key]]['gold']for s in ct])for key in 'ab']
    idx=np.arange(330)
    def margin(t0):return t0[idx,1,ga[:330]]-t0[idx,1,gb[:330]]
    v=margin(y)
    out['sign']={}
    for name in p.files:
        u=margin(p[name])
        out['sign'][name]=dict(match=g.ci((np.sign(v)==np.sign(u)).astype(float)),abs=g.avg(abs(u)),observed=g.avg(abs(v)))
    a=np.array([i for i,c in enumerate(ct)if c['kind']=='true'])
    top=z['y40'].argmax(-1)
    adv=np.sort(z['y40'][:,3],axis=1);lead=adv[:,-1]-adv[:,-2]
    same=(top[a,0]==top[a,3])&(top[a,0]==top[a+1,3])&(abs(lead[a]-lead[a+1])<=1)
    out['aliases']={}
    for name,u in [('all',a),('matched',a[same])]:
        if not len(u):continue
        group=Family(fg[u])
        out['aliases'][name]=dict(n=len(u),families=group.n,adv=group.ci(mse(y[u+1,1])-mse(y[u,1])),pred=group.ci(mse(p['rec20'][u+1,1])-mse(p['rec20'][u,1])))
    out['count']={}
    for src,rows in [('dev',rr[:n]),('test',rr[n:])]:
        out['count'][src]=dict(families=len(set(r['family']for r in rows)),species=len(set(r['id']for r in rows)),names=len(rows),positions=sum(r['end']-5 for r in rows))
    save(D/'additional.json',out)
    print(out,flush=True)
def audit(refit):
    args=get96();dr,dt,rr,n,d,ct,z,p,y=args
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    need(not {r['id']for r in rr[:n]}&{r['id']for r in rr[n:]},'overlap')
    for r in rr:need(tk.encode(r['text']).ids==r['ids'],'token')
    for path,rows in [(dr,rr[:n]),(dt,rr[n:])]:
        i,j=pos(rows);m=np.load(path/'pos.npz')
        need(np.array_equal(i,m['row']) and np.array_equal(j,m['role']),'packing')
        for l in stages:
            u=raw(path,l)
            need(u.shape==(len(j),5120) and np.isfinite(u).all(),'native field')
    fg=np.array([rr[n+s['a']]['family']for s in ct[:330]])
    def avg(v):return float(np.mean([v[fg==f].mean()for f in sorted(set(fg))]))
    a=jsonread(D/'result.json')
    def cm(v):
        u=v.astype(float)
        b0=(u[:,0]+u[:,2])/2;b1=(u[:,1]+u[:,3])/2
        return center(np.stack([(b0+b1)*.5,(b0-b1)*.5],axis=1))
    goal=cm(z['y40'][:330])
    need(abs(goal-y[:330]).max()<1e-10,'sign')
    for v in p.files:
        for ind,label in enumerate('CM'):
            err=avg((p[v][:330,ind]-goal[:,ind])**2)
            need(abs(err-a['score']['main']['methods'][v][label]['mse'])<1e-10,'MSE')
    for label,u in zip(ranks[1:],z['cut40']):
        for ind,metric0 in enumerate('CM'):
            gain=1-avg((cm(u)[:,ind]-goal[:,ind])**2)/avg((p['mean'][:330,ind]-goal[:,ind])**2)
            need(abs(gain-a['intervention']['main'][label][metric0]['ci'][0])<1e-10,'gain')
        need(abs(avg(u.argmax(-1)==z['y40'][:330].argmax(-1))-a['intervention']['main'][label]['top']['ci'][0])<1e-10,'top')
    if refit:
        more(*args)
        v=generate(dr,lambda *x:print(clock(),*x,flush=True),False)
        err=max(float(abs(v[k]-p[k]).max())for k in p.files)
        need(err<1e-6,'refit')
        save(D/'audit.json',dict(delta=err,prior=PRE95,held=sha(dt/'index.json'),dev=sha(dr/'index.json'),time=clock()))
        print('rebuild',err)
def manifest():
    if (D/'refined.json').exists():valid96('refine1')
    files=sorted([u for u in D.rglob('*') if u.is_file() and u!=D/'final.json'])+sorted(Path(__file__).parent.glob('p4596_*.py'))
    data={u.resolve().relative_to(ROOT).as_posix():sha(u)for u in files}
    if (D/'final.json').exists():need(jsonread(D/'final.json')['files']==data,'manifest')
    else:save(D/'final.json',dict(phase=4596,time=clock(),offline=True,parent=PRE95,files=data))
    print(len(files),sha(D/'final.json'))
if __name__=='__main__':
    audit(sys.argv[-1]!='final')
    if sys.argv[-1]=='final':manifest()
