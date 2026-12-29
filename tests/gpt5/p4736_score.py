"""Frozen and descriptive endpoints, diagnostics and test rows."""
from p4736_predict import *
import json
def sq(v):return (v*v).sum(-1)
def rel(err,base):return float(1-err.sum()/base.sum()) if base.sum() else None
def margin(v):return v[...,3]-np.delete(v,3,axis=-1).mean(-1)
def jointsign(v):return np.where((v>.01).all(0),1,np.where((v<-.01).all(0),-1,0))
def balanced(x,y):
    return [float((x*y>0).mean())]+[float((x[b]*y[b]>0).mean())if b.any()else None for b in (y>0,y<0)]
def flow(tag):
    d=R/tag;doc=read(R/f'{tag}.json');rows=doc['rows'];a=read(d/'arms.json')
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    assert sha(d/'forecast.npz')==read(d/'forecast.json')['sha']and (d/'forecast.npz').stat().st_mtime<(d/'map.npz').stat().st_mtime
    for k,h in read(R/'seal.json').items():assert sha(ROOT/k)==h
    s=np.load(d/'scores.npz');u=np.load(d/'map.npz');f=np.load(d/'forecast.npz')
    m=read(d/'meta.json');j=m['unit'];unit=doc['units'][j]
    L=s['logits'].astype(float);t=s['tokens'][:,:,0];kl=s['kl'];winner=L.argmax(-1)
    assert np.isfinite(L).all()and np.isfinite(kl).all()
    old=old35/tag;tr=np.load(old/'scores.npz')['logits'];prevA=read(old/'arms.json')
    check=read(d/'audit.json')
    for label in ['natural','NR','both','x-1','x1','x-0.25','x0.25','zero']:
        check[label]=float(abs(L[a.index(label),960:]-tr[prevA.index('x0'if label=='zero'else label),[0,1284,1287]]).max())
    assert len(set(r['name'] for r in rows[:960]))==320
    gu=u['gu'].astype(float);z=u['z'][0,:,j].astype(float);gp=gu[:,:,j];up=gu[:,:,3+j]
    # Count final two blocks after B32 separately, before target MLP.
    T=u['T'].astype(float)[:,:,:,:,j+3]
    raw=up*u['rms'][:,:,0]
    hist=raw-T[-2:].sum((0,1))
    check['project']=float(abs(hist[12]-hist[0]).max())
    check['perp']=float(abs(hist[13]-hist[1]).max())
    y=up[0];near=abs(y)<=m['near']
    flip=up*y<0;cut=flip[1];good=winner[0]==[r['gold'] for r in rows]
    good&=np.sort(L[0])[:,-1]>np.sort(L[0])[:,-2]
    corr=t[0]==np.array([doc['cols'][r['gold']][0]for r in rows])
    ix=np.arange(len(rows));new=(ix<960)&(ix%3!=0);both=np.r_[np.repeat(good[:960].reshape(320,3)[:,1:].all(1),3),[False]*3]
    b=a.index('zero');E=sq(center(L-L[0]));bad=t!=t[0]
    check['pair']=float(abs(((L-L[0])[...,None]-(L-L[0])[...,None,:]).__pow__(2).sum((-1,-2))/22-E).max())
    freq=np.random.default_rng(4736).integers(320,size=(10000,320))
    primary={}
    for k in ['zero','z14','fixedJ','wrongJ']:
        err=(E[a.index(k)]-E[a.index('joint')])[new].reshape(320,2).mean(1)
        ci=np.quantile(err[freq].mean(1),[.025/12,1-.025/12])
        primary[k]=[float(err.mean()),*ci.tolist()]
    base=L[0]-L[b];J=(L[-3]-L[-4])/(.5*m['scale'])
    train,_=prep(tag)
    check['mean']=float(abs(train.mean(0)-f['mean']).max())
    check['z']=float(abs(gp[0]/(1+np.exp(-gp[0]))*y-z).max())
    assert max(check.values())<.01,check
    out=dict(model=tag,unit=unit,checks=check,primary=primary,sets={})
    sets=dict(new=new,qualified=new&both,old=(ix<960)&~new,near=new&near,far=new&~near,
              f1=new&(ix%3==1),f2=new&(ix%3==2),added=new&np.array([r['source']=='4736' for r in rows]))
    for lab,i in sets.items():
        if not i.any():continue
        def total(x):return int(x[i].sum())
        stats=dict(n=total(new|~new),positive=total(y>0),correct=total(good),first=total(corr),arms={},pred={},
            cross=total(hist[0]*y<0),nearThreshold=m['near'],negGate=total(gp[0]<0))
        for l,k in enumerate(a):
            v=dict(E=float(E[l,i].mean()),KL=float(kl[l,i].mean()),change=total(bad[l]),saved=total(bad[b]&~bad[l]),hurt=total(~bad[b]&bad[l]),gain=rel(E[l,i],E[b,i]))
            if l<len(up):
                v.update(flip=total(flip[l]),recover=total(cut&~flip[l]),harm=total(~cut&flip[l]),upGain=rel((up[l,i]-y[i])**2,(up[1,i]-y[i])**2))
            stats['arms'][k]=v
        for k in ['p0','p8','p14']:
            v=f[k];sign=balanced(v[i,1],y[i])
            r=dict(up=sign,bal=float(np.mean(sign[1:]))if None not in sign else None)
            for name,yr,pr,null in [
                    ('z',z,v[:,0],f['mean'][0]),('Up',y,v[:,1],f['mean'][1]),
                    ('J',center(J),center(v[:,2:13]),center(f['mean'][2:13])),
                    ('product',center(base),center(v[:,2:13])*v[:,:1],center(f['mean'][13:24])),
                    ('direct',center(base),center(v[:,13:24]),center(f['mean'][13:24])),
                    ('fixedJ',center(base),center(f['mean'][2:13])*v[:,:1],center(f['mean'][13:24])),
                    ('oracle',center(base),center(J)*z[:,None],center(f['mean'][13:24]))]:
                r[name]=rel((yr[i]-pr[i])**2,(yr[i]-null)**2)
            stats['pred'][k]=r
        out['sets'][lab]=stats
    if tag=='glm':
        aux=np.load(d/'split.npz')['logits'].astype(float)
        diff=np.concatenate([L[None,-4:],aux[:,1:]],axis=0)
        delta=diff[:,1::2]-diff[:,::2]
        effect=delta[0]-delta[1];g=effect[:,:,3];opp=-np.delete(effect,3,axis=-1).mean(-1)
        signs=np.array([jointsign(margin(r))for r in delta])
        leave=delta[0,:,:,3,None]-(np.delete(delta[0],3,axis=-1).sum(-1,keepdims=True)-np.delete(delta[0],3,axis=-1))/9
        es=margin(effect)
        check['margin']=float(abs(es-g-opp).max())
        interaction=delta[0]-delta[3]-delta[4]+delta[1]
        np.savez(R/'glm_split.npz',delta=delta,signs=signs,gray=g,opp=opp,leave=leave,interaction=interaction)
        out['glm']={}
        sets.update(pos=new&(signs[0]>0),oldAnchor=ix==962)
        for lab,i in sets.items():
            if not i.any():continue
            vals=dict(n=int(i.sum()),positive=(signs[:,i]>0).sum(1).tolist(),negative=(signs[:,i]<0).sum(1).tolist(),
                stableDrop=int(((leave[:,i]>.01).all((0,2))).sum()),doses=[])
            for l in range(2):
                y0=effect[l];sl=slice(24+11*l,35+11*l)
                vals['doses'].append(dict(gray=float(g[l,i].mean()),opp=float(opp[l,i].mean()),shift=float(y0[i].mean()),
                    grayOnly=int(((g[l,i]>0)&(opp[l,i]<=0)).sum()),oppOnly=int(((g[l,i]<=0)&(opp[l,i]>0)).sum()),
                    both=int(((g[l,i]>0)&(opp[l,i]>0)).sum()),effect=float(es[l,i].mean()),
                    total=margin(delta[:,l,i]).mean(1).tolist(),interaction=float(margin(interaction[l,i]).mean()),
                    mean=y0[i].mean(0).tolist(),predict={k:rel(center(y0[i]-f[k][i,sl])**2,center(y0[i]-f['mean'][sl])**2)for k in ['p0','p8','p14']}))
            out['glm'][lab]=vals
    np.savez(R/f'{tag}_read.npz',hist=hist,up=up,z=z,E=E,J=J,near=near,correct=good,both=both,new=new)
    write(R/f'{tag}_results.json',out)
    print(tag,primary,'NR errors',int(cut[new].sum()),'audit',max(check.values()),flush=True)
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    with (R/f'{tag}_cases.jsonl').open('w',encoding='utf8') as o:
        for i,r in enumerate(rows):
            rec=dict(model=tag,row=i,text=r['text'],name=r['name'],N=r['N'],R=r['R'],last=len(r['ids'])-1,gold=vocab[r['gold']],
                     first=tok.decode([int(t[0,i])]),winner=vocab[winner[0,i]],unit=unit,z=float(z[i]),up=float(y[i]),near=bool(near[i]),
                     pred14=f['p14'][i].tolist(),arms={k:[int(t[l,i]),vocab[winner[l,i]],float(E[l,i]),float(kl[l,i])] for l,k in enumerate(a)})
            if tag=='glm':rec['delta']=delta[:,:,i].tolist()
            print(json.dumps(rec,ensure_ascii=False,separators=(',',':')),file=o)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:flow(tag)
