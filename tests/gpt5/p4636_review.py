from p4636_score import *
from p4636_edit import panel
def compare(doc):
    rr=doc['rows'];f=valid36('edit1');e=read(f/'info.json')
    assert e['panel']==panel(doc)
    a=e['audit'];X=np.load(valid36('reload1')/'scores.npy').astype(float)
    Y=np.load(valid36('dose1')/'scores.npy').astype(float)
    assert abs(X[:,0]-Y[:,0]).max()<.002
    gold=np.array([rr[i]['gold']for i,j,k in e['panel']])
    def classify(v):
        y=v[:,:,:11].argmax(-1);y[:,12:16]=v[:,12:16,11:13].argmax(-1)
        return y
    x=X[:,0];raw=classify(x);ok=(raw[:,:8]==gold[:,None]).all(1)
    both=lambda b:int(b.reshape(-1,2).all(1).sum())
    assert (ok[::2]==ok[1::2]).all()
    K=[0,1,4,5];L=[2,3,6,7]
    w=x.copy();w[:,:,1]+=1+x[:,0,:11].max(-1)[:,None]-x[:,0:1,1]
    out=dict(eligible=both(ok),old=np.bincount(gold,minlength=11).tolist(),cases=[],arms={})
    def gap(u):
        return u[:,:,1]-np.delete(u[:,:,:11],1,axis=-1).max(-1)
    for k,u in dict(uniform=w,plain=X[:,1],protected=X[:,2],minimum=Y[:,1],half=Y[:,2]).items():
        y=classify(u);diff=y!=raw;teach=y[:,K]==1
        guard=~diff[:,L+[i for i in range(8,18)]].any(1)
        tight=guard&teach.all(1);wide=guard&teach[:,::2].all(1)
        b=u[:,2:4,:11]-x[:,2:4,:11];leak=np.max(abs(b-b[:,:,9:10]),axis=(1,2))
        rec={}
        for z,m in dict(all=np.ones_like(ok),qualified=ok).items():
            count=lambda v:int((m&v).sum())
            rec[z]=dict(n=int(m.sum()),train=count(teach[:,0]),teachings=teach[m].sum(0).tolist(),target=count(teach.all(1)),safe=count(guard),strict=count(tight),wide=count(wide),strictBoth=both(m&tight),wideBoth=both(m&wide),
                        harm=[int(diff[m][:,idx].sum())for idx in [L,[8,9,10,11],[12,13,14,15],[16,17]]],
                        neighbour=int(diff[m,2:4].sum()),neighbourAlt=int(diff[m,6:8].sum()),safeNeighbour=count(~diff[:,L].any(1)),minGap=float(np.median(gap(u)[m,0])),medianLeak=float(np.median(leak[m])),maxLeak=float(leak[m].max()))
        out['arms'][k]=rec
    for h,(i,j,k)in enumerate(e['panel']):
        out['cases'].append(dict(names=[rr[n]['name']for n in (i,i+1,j,j+1)],eligible=bool(ok[h]),base=raw[h].tolist(),edited=classify(X[:,2])[h].tolist(),gap=[gap(v)[h,:8].tolist()for v in (x,X[:,2])]))
    for k in ['norm','minGap','maxLeak','raw','plain']:
        out[k]=np.quantile([o[k]for o in a],[0,.5,1],axis=0).tolist()
    out['cap']=sum(o['raw']>o['cap']for o in a)
    write(H/'guard.json',out)

def audit(doc):
    rr=doc['rows'];l=read(H/'lock.json');ts=l['ts'];r=[rr[i]for i in ts];q=Panel(r)
    for k,h in l['files'].items():assert sha(ROOT/k)==h
    assert not set(rr[i]['group']for i in l['tr'])&set(q.ff)
    assert l['time']<read(H/'test1/plan.json')['start']
    for dir0 in H.iterdir():
        if dir0.is_dir() and dir0.name!='split1':valid36(dir0.name)
    path=H/'causal1';y=np.load(path/'y.npy').astype('d');energy=np.load(path/'energy.npy');ge=np.load(path/'gradenergy.npy')
    d=pair(y-y[0]);f=y.argmax(-1);flip=f[0]!=f[1]
    out={'arms':{},'residualPower':interval(q.agg(ge[1]),q.agg(ge[0]))}
    for j,k in enumerate(read(path/'audit.json')['arms']):
        out['arms'][k]=dict(removed=interval(q.agg(energy[j]),q.agg(energy[0])),rms=q.rms(d[j]),attenuation=q.gain(d[j]**2,d[1]**2),rmsChange=q.rms(d[j]-d[1]),switched=int(sum(f[j]!=f[0])),same=int(sum(flip&(f[j]==f[1]))),back=int(sum(flip&(f[j]==f[0]))))
    u,v=np.load(H/'test1/y.npy').astype('d');effects=np.load(H/'effect.npz');base=np.load(H/'base.npz')['x14'][ts]
    t0=effects['product'][ts];t1=effects['mean'][ts]
    err=lambda w:q.agg(center(v-u-w)**2).mean()*11*11/55
    ratio=1-err(t0)/err(t1)
    assert abs(ratio-read(H/'summary.json')['effect']['product']['gain'][0])<1e-6
    actual=u.argmax(1);second=np.argsort(u,axis=1)[:,-2];post=v.argmax(1)
    assert (flip==(post!=actual)).all()
    out['auditGain']=ratio;out['third']=int(sum(flip&(post!=second)))
    out['jointLeaderRunner']=int(sum((actual==base.argmax(1))&(second==np.argsort(base,axis=1)[:,-2])))
    out['examples']=[dict(name=r[i]['name'],origin=r[i]['origin'],gold=r[i]['gold'],values=[center(w[i]).tolist()for w in (u,v,base,base+t0,u+t0)])for i in np.where(flip)[0]]
    a=read(H/'split2/source.json')
    out['split']={'n':len(a['idx'])//2,'err':a['err']}
    for k in ['grad','linear','actual']:
        m=np.array(a[k]).sum(0)
        out['split'][k]=dict(projection=(m[0,1:]/m[0,0]).tolist(),power=(np.diag(m)[1:]/m[0,0]).tolist())
        assert abs(sum(out['split'][k]['projection'])-1)<.0001
    write(H/'mechanism.json',out)
if __name__=='__main__':
    check_write(H,1<<30);doc=read(H/'design.json');compare(doc);audit(doc)
