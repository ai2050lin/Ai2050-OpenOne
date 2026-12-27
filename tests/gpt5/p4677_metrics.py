"""Predeclared contrasts, family-cluster intervals, and one traceable item."""
from p4677_panel import *

panel=read(B/"panel.json")["test"]
labels=np.repeat([[v["outer"],v["inner"]] for v in panel],2,axis=0)
n=len(labels)
idx=np.arange(n)
focus=np.array([1,0,0,1]*2+[0,1]*2)
target=labels[:,focus]
valid=labels[:,0]!=labels[:,1]
sample=np.random.default_rng(4677).multinomial(40,np.full(40,1/40),size=20000)
allnames=np.ones(n,bool)
flip=np.array([2,3,0,1,6,7,4,5,9,8,11,10])
modes={"cross":(slice(0,8),4,np.array([1,-1,-1,1])),"direct":(slice(8,12),2,np.array([-1,1]))}


def cluster(x,mask):
    return (x.reshape(n,-1).mean(1)*mask).reshape(40,4).sum(1)


def interval(x,mask=allnames,den=None,kind="mean"):
    a=cluster(x,mask)
    b=cluster(np.ones(n) if den is None else den,mask)
    stats=np.r_[a.sum(),sample@a]/np.r_[b.sum(),sample@b]
    if kind=="rms":
        stats=np.sqrt(stats)
    if kind=="R":
        stats=1-stats
    return [float(stats[0]),*np.quantile(stats,[.0125,.9875]).tolist()]


def margin(z):
    return z[idx,:,labels[:,1]]-z[idx,:,labels[:,0]]


def contrasts(m):
    x=m[:,:8].reshape(n,2,4)
    return np.stack([x@v/4 for v in [[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]]],2)


def center(x):
    return x-x.mean(-1,keepdims=True)


def counts(ok):
    return [int(ok[valid,s].all(1).sum()) for s in [slice(0,4),slice(4,8),slice(8,10),slice(10,12),slice(8,12),slice(0,8)]]


def behavior(z,anon):
    hits=z.argmax(2)==target
    unknown=anon.argmax(2)==target
    eligible=valid&hits[:,8:].all(1)&~unknown[:,8:].all(1)
    co=contrasts(margin(z))
    other=contrasts(margin(z[idx^2]))
    blank=contrasts(margin(anon))
    out=dict(total=int(valid.sum()),groups=int(valid.reshape(40,4).any(1).sum()),
             all=counts(hits),unknown=counts(unknown),eligible=int(eligible.sum()),
             by_cell=hits[valid].mean(0).tolist(),same=int((~valid).sum()),
             same_all=int(hits[~valid,:8].all(1).sum()),qualified_full=int(hits[eligible,:8].all(1).sum()))
    for w in range(2):
        r,p,c=co[:,w].T
        out[str(w)]=dict(C=interval(c,valid),P=interval(p,valid),R=interval(r,valid),
                          absP=interval(abs(p),valid),vsP=interval(c-abs(p),valid),
                          vsAnon=interval(c-blank[:,w,2],valid),vsOther=interval(c-other[:,w,2],valid),
                          recent=int((p<0)[valid].sum()),positive=int((c>0)[valid].sum()))
    out["direct"]=interval(np.diff(margin(z)[:,8:].reshape(n,2,2),axis=2)/2,valid)
    return out,eligible

def loaded(tag):
    d=B/tag[0]
    for f in [d,B/(tag[0]+"t")]:
        for key,h in read(f/"done.json").items():
            assert sha(f/key)==h,key
    rows=read(B/f"{tag}_test.json")
    full=np.load(d/"scores.npy").astype(float)
    z=full[:n]
    anon=full[n+np.array([r['end']-r['start'] for r in rows[:n*12:12]])-1]
    arms={k:v.reshape(n,12,11).astype(float) for k,v in np.load(d/"arms.npz").items()}
    assert all(abs(arms[k]-z).max()<.005 for k in ["replay","cancel_restore","rescue"])
    return rows,z,anon,arms


def causal(z,arms,site,mode):
    s,w,v=modes[mode]
    def measure(x):
        return margin(x)[:,s].reshape(n,2,w)@v/w
    def dist(x):
        a,b=np.split(x[:,s],2,1)
        return center(a-b)**2
    def quantity(k):
        return center((arms[k]-z)[:,s])**2
    def same(x):
        return x[:,s].argmax(2)==target[:,s]
    def pair(k):
        return site[k].reshape(n,12)[:,s].astype(float)
    y=measure(z)
    out=dict(role=interval(y,valid),contraction=interval(pair('result')**2,den=pair('delta')**2),
             radius=interval(pair("radius")),template_ms=interval(dist(z)),perturb={})
    for k in ["word","focus","noise"]:
        out["perturb"][k]=interval(quantity(k),den=quantity("focus"),kind="rms")
    losses={}
    out["arms"]={}
    for k,a in arms.items():
        loss=losses[k]=y-measure(a)
        entry=dict(loss=interval(loss,valid),damage=int((same(z)&~same(a))[valid].sum()),
                  gain=int((~same(z)&same(a))[valid].sum()),all=int(same(a)[valid].all(1).sum()),
                  template=interval(dist(a)-dist(z)),effect_ms=interval(quantity(k)),
                  loss_per=[interval(x,valid) for x in loss.T])
        if k in ["op","negative","null"]:
            goal=z[:,flip]
            entry.update(recovery=interval(center((a-goal)[:,s])**2,den=center((z-goal)[:,s])**2,kind="R"),
                         flip_hits=int((a[:,s].argmax(2)==target[:,flip][:,s])[valid].sum()),
                         baseline=int((z[:,s].argmax(2)==target[:,flip][:,s])[valid].sum()),
                         goal_hits=int(same(z)[valid].sum()))
        out["arms"][k]=entry
    out['vs_random']=interval(dist(arms['cancel_block'])-dist(arms['cancel_random']))
    for j,key in enumerate(["first","second"]):
        x=losses['ko_'+key]
        out[key+'_selectivity']=interval(x[:,j]-x[:,1-j],valid)
        out[key+'_vs_active']=interval(x[:,j]-losses['ko_active'][:,j],valid)
    out["common_vs_active"]=interval(losses["ko_common"]-losses["ko_active"],valid)
    return out


def run(tag):
    d=B/tag[0]
    train=B/(tag[0]+"t")
    rows,z,anon,arms=loaded(tag)
    site=np.load(d/"site.npz")
    a=np.load(train/"trace.npz")
    h=a["states"][:,0].mean(1)[:,4:]
    m=a["mid"].mean(1)[:,4:]
    rat=np.stack([m[4:33]/h[4:33],h[5:34]/m[4:33]],1).mean(2)
    cand=read(train/"candidate.json")
    assert np.isfinite(rat).all() and np.unravel_index(rat.argmin(),rat.shape)==(cand['block']-4,1)
    tr=np.load(d/"trace.npz")
    assert all(np.isfinite(v).all() for v in tr.values())
    assert tr['states'][:,3].max()<1e-6
    out,eligible=behavior(z,anon)
    out['direct_ok_ids']=idx[eligible].tolist()
    out['branch']=cand
    out['err']={k:float(abs(arms[k]-z).max()) for k in ['replay','rescue','cancel_restore']}
    out['peak']=(tr["states"][:,1].mean(1)).argmax(0).tolist()
    out['example']={}
    for k,a in dict(natural=z,anonymous=anon,**arms).items():
        out['example'][k]=dict(winners=[colors[i] for i in a[1].argmax(1)],
                            margins=margin(a)[1].tolist(),red=a[1,:,8].tolist(),green=a[1,:,4].tolist())
    for mode in modes:
        out[mode+'_test']=causal(z,arms,site,mode)
    with (B/(tag+'_detail.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['name','group','i','frame','gold','natural','anon','correct','direct_ok','margin',*colors])
        for i in range(n):
            for j in range(12):
                writer.writerow([panel[i//2]['names'][i%2],panel[i//2]['group'],i,j,colors[target[i,j]],
                                 colors[z[i,j].argmax()],colors[anon[i,j].argmax()],z[i,j].argmax()==target[i,j],
                                 eligible[i],z[i,j,labels[i,1]]-z[i,j,labels[i,0]],*z[i,j]])
    write(B/(tag+'_metrics.json'),out)
    print(tag,out['all'],out['eligible'],out['err'])


if __name__=='__main__':
    check_write(B,1<<25)
    old.verify(B/"seal.json")
    old.verify(B/"lock.json")
    for tag in sys.argv[1:] or models:
        run(tag)

