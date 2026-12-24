from p4595_generate import *
def inter(y):return y[:,0]-y[:,1]-y[:,2]+y[:,3]
def mse(y):return (y**2).reshape(len(y),-1).mean(1)
class Family:
    def __init__(self,f):
        u,b=np.unique(f,return_inverse=True);n=len(u)
        self.n=n
        self.C=(np.arange(n)[:,None]==b).astype(float)
        self.C/=self.C.sum(1,keepdims=True)
        r=np.random.default_rng(4595)
        self.T=r.multinomial(n,np.full(n,1/n),8000)/n
    def avg(self,x):return float((self.C@x).mean())
    def ci(self,x):
        m=self.C@x
        return [float(m.mean()),*np.quantile(self.T@m,[.025,.975]).tolist()]
    def compare(self,p,b):
        x=self.C@p;y=self.C@b;d=x-y
        gs=1-(self.T@x)/np.maximum(1.e-15,self.T@y)
        rng=np.random.default_rng(4595)
        t=(2*rng.integers(0,2,(50000,len(x)))-1)@d
        return dict(gain=[float(1-x.mean()/y.mean()),*np.quantile(gs,[.025,.975]).tolist()],
                    p=float((1+(abs(t)>=abs(d.sum())-1e-12).sum())/50001))
def holm(stats):
    hi=0
    for i,k in enumerate(sorted(stats,key=lambda k:stats[k]['p'])):
        z=stats[k];hi=max(hi,min(1,z['p']*(len(stats)-i)))
        z['holm']=hi;z['pass']=bool(hi<.05 and z['gain'][0]>=.02 and z['gain'][1]>0)
def read():
    guard95();train=validate95('dev1');held=validate95('test1')
    seal=jsonread(D/'seal.json')
    for k,v in seal['inputs'].items():check(ROOT/k,v)
    need(jsonread(train/'index.json')['end']<=seal['time']<jsonread(held/'index.json')['start'],'time')
    rows,cc=read95('test');a,b0=[np.array([c[k]for c in cc])for k in 'ab']
    kind=np.array([c['kind']for c in cc])
    fg=np.array([rows[j]['family']for j in a])
    fr=np.array([rows[j]['frame']for j in a])
    z=np.load(held/'trace.npz');p=np.load(D/'pred.npz')
    return rows,cc,a,b0,kind,fg,fr,z,p
def compete(Y,P,f):
    w=Family(f)
    err=np.array([mse(v[:,:4]-Y[:,:4])for v in P])
    stats={f'H{a}vsH{b}':w.compare(err[a],err[b]) for a in (4,3) for b in range(a)}
    stats['Ivs0']=w.compare(mse(inter(P[4])-inter(Y)),mse(inter(Y)))
    holm(stats)
    out=dict(n=len(Y),families=w.n,tests=stats)
    for name,ix0 in [('main',[0,1,2,3]),('clean',[0,3]),('cross',[1,2]),('dose',[4,5,6,7,8])]:
        out[name]=[dict(mse=w.avg(mse(v[:,ix0]-Y[:,ix0])),top=w.avg((v[:,ix0].argmax(-1)==Y[:,ix0].argmax(-1)).mean(1)))for v in P]
    out['effect']={}
    for name,fun in [('q',lambda x:(x[:,0]+x[:,1]-x[:,2]-x[:,3])/2),('m',lambda x:(x[:,0]-x[:,1]+x[:,2]-x[:,3])/2),('i',inter)]:
        t=fun(Y)
        out['effect'][name]=dict(power=w.avg(mse(t)),gain=[1-w.avg(mse(fun(v)-t))/w.avg(mse(t))for v in P])
    return out
def signal(z,j,c):
    y=z[j]
    return np.take_along_axis(y,c[j,None,None],axis=-1)[...,0]
def conflict(Y,P,fg,z,j,cc1,cc2):
    w=Family(fg[j]);y=Y[j]
    r=lambda arr:signal(arr,j,cc1)-signal(arr,j,cc2)
    s=r(Y);t=y.argmax(-1)
    pred=r(P[4])
    q=(s[:,0]+s[:,1]-s[:,2]-s[:,3])/2
    m=(s[:,0]-s[:,1]+s[:,2]-s[:,3])/2
    loss=lambda a,b: ((s[:,0]-s[:,a])+(s[:,b]-s[:,3]))/2
    qcut=loss(6,7);mcut=loss(4,5);both=loss(8,8)
    a,b=cc1[j],cc2[j]
    tab=dict(n=len(j),families=w.n,q=w.ci(q),m=w.ci(m),mMinusQ=w.ci(m-q),absI=w.ci(abs(inter(s))),signedI=w.ci(inter(s)),gap=w.ci(s[:,0]-s[:,3]),
        qCut=w.ci(qcut),mCut=w.ci(mcut),bothCut=w.ci(both),excess=w.ci(both-qcut-mcut),arms=s.mean(0).tolist(),
        flips=[int((t[:,v]!=a).sum())for v in range(11)],
        qWin=int((t[:,1]==a).sum()+(t[:,2]==b).sum()),mWin=int((t[:,1]==b).sum()+(t[:,2]==a).sum()),
        h4I=w.ci(abs(inter(pred))),signI=w.avg((np.sign(inter(s))==np.sign(inter(pred))).astype(float)))
    for name,i,k in [('q',2,9),('m',1,10)]:
        tab[name+'VsRoll']=w.ci((s[:,0]-s[:,i])-(s[:,0]-s[:,k]))
    tab['mass']=z['mass'][:,j].mean((1,3)).tolist()
    return tab
def analyze():
    rows,cc,a,b0,kind,fg,fr,z,p=read()
    Y=center(z['y40']);P=np.stack([p[f'H{h}_40']for h in range(5)])
    ca=Y[:,0].argmax(1);cb=Y[:,3].argmax(1)
    ga,gb=[np.array([rows[i]['gold']for i in x]) for x in (a,b0)]
    N=len(a)//2;need((fr[:N]==0).all()and(fr[N:]==1).all(),'frame')
    st=(ca!=cb)&(ca==np.roll(ca,N))&(cb==np.roll(cb,N))
    fact=st&(ca==ga)&(cb==gb)
    out={}
    for label,mask0 in [('main',(kind=='color')&(fr==1)),('common',(kind=='color')&(fr==0)),('random',(kind=='random')&(fr==1)),('stable',(kind=='color')&(fr==1)&st),('fact',(kind=='color')&(fr==1)&fact)]:
        j=np.flatnonzero(mask0)
        if not len(j):continue
        table=out[label]=compete(Y[j],P[:,j],fg[j])
        table.update(disagree=int((ca[j]!=cb[j]).sum()),correct=int(((ca[j]==ga[j])&(cb[j]==gb[j])).sum()))
        if label in ('stable','fact'):table['conflict']=conflict(Y,P,fg,z,j,ca,cb)
        print(label,len(j),table['families'],[round(x['mse'],4)for x in table['main']],flush=True)
    j=np.flatnonzero((fr==1)&(kind=='true'));k=j+1
    need((kind[k]=='wrong').all()and(a[j]==a[k]).all(),'alias')
    adv=np.sort(Y[:,3],axis=-1)[:,-1]-np.sort(Y[:,3],axis=-1)[:,-2]
    match=(ca[j]==cb[j])&(ca[j]==cb[k])&(abs(adv[j]-adv[k])<=1)
    out['alias']={}
    for label,flag in [('all',np.ones(len(j),bool)),('matched',match),('correct',match&(ca[j]==ga[j]))]:
        u=j[flag]
        if not len(u):continue
        w=Family(fg[u])
        def calc(y):
            de=mse(y[:,1]-y[:,0])
            return w.ci(de[u+1]-de[u])
        out['alias'][label]=dict(n=len(u),families=w.n,advantage=calc(Y),pred=[calc(v)for v in P],
            flips=[int((Y[h,1].argmax(1)!=ca[h]).sum())for h in [u,u+1]])
    j=np.flatnonzero((fr==1)&(kind=='color'))
    w=Family(fg[j]);out['trajectory']={}
    for l in (26,32,40):
        T=center(z['y'+str(l)][j,:4]);u=p['H4_'+str(l)][j,:4]
        out['trajectory'][str(l)]=dict(variance=w.avg(mse(T-T.mean((0,1)))),mse=w.avg(mse(T-u)),iPower=w.avg(mse(inter(T))),iGain=w.compare(mse(inter(T)-inter(u)),mse(inter(T)))['gain'])
    save(D/'scores.json',out)
if __name__=='__main__':analyze()
