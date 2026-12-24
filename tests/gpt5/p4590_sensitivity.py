from p4590_compare import *
def analyze():
    d=verify90('clamp1');check(D/'clamp.md',jsonread(d.parent/'offline_plan.json')['design']['plan'])
    x=np.load(d/'scores.npz');J=x['J']
    need(np.array_equal(J,(4*E[:,None]+np.arange(4)).ravel()),'cohort')
    diff=lambda a:cent((x[a+'1'].astype(float)-x[a+'-1'])*10)
    s=diff('normal');wt=weights9(fam9[E])
    def avg(v):return wt@v.reshape(len(E),-1).mean(1)
    den=avg(s*s)
    f=ix9['SAEL6'];ii=J//4==f
    def read(v):
        return dict(loss=ci(1-avg(v*s)/den),energy=ci(1-avg(v*v)/den),purple=(v[ii,8]-v[ii,7]).tolist(),blue=(v[ii,8]-v[ii,1]).tolist())
    report={k:read(diff(k)) for k in ['normal','midBoth','earlyBoth','gate','up','both','attention']}
    q=np.load(D/'projection.npz')
    report['observed']=ci(avg(s*cent(q['parts'][J,24:,3].sum(1)))/den)
    report['interaction']=ci(avg((s-diff('gate')-diff('up')+diff('both'))*s)/den)
    print({k:np.round(z['loss'] if isinstance(z,dict)else z,4).tolist()for k,z in report.items()})
    save(D/'clamp.json',report)
def forecast():
    d=verify90('path1');x=np.load(d/'scores.npz')
    lens=np.load(d/'lens.npz')
    z=cent((x['plus'][:4*N].astype(float)-x['minus'][:4*N])*10)
    loo=jsonread(D/'atlas.json')['loo'];a=[loo[t['id']]for t in test]
    raw=np.repeat(np.array([t.get('center',[0]*11)for t in a]),4,0)
    groups=np.repeat(fam9,4)
    t0=np.arange(len(z))%2==0;ok=np.repeat([v['n']>=3 for v in a],4)
    def cv(axes,use):
        p=np.empty_like(z)
        for g in np.unique(groups):
            train=(groups!=g)&t0&use
            val=groups==g
            if axes is None:p[val]=z[train].mean(0);continue
            a=np.stack(axes,-1);w=np.linalg.lstsq(a[train].reshape(-1,len(axes)),z[train].ravel(),rcond=None)[0]
            p[val]=a[val]@w
        return p
    predictions={};out={'plan':sha(D/'fit.md')}
    for key,use in [('all',np.ones(len(z),bool)),('supported',ok)]:
        valid=use&~t0;sel=use[::4];wt=weights9(fam9[sel])
        est={'zero':np.zeros_like(z),'mean':cv(None,use)}
        if key=='supported':est.update(genus=raw,calibrated=cv([raw],use))
        for l in [20,26,32,36,39]:
            h=lens['h'+str(l)][:4*N].astype(float)
            v=cent((h[:,1]-h[:,2])*10);a=cent(h[:,0])
            est['scaled'+str(l)]=cv([v],use)
            est['gated'+str(l)]=cv([v,cent(a*v)],use)
        score=lambda x:wt@((x[valid]-z[valid])**2).reshape(sel.sum(),-1).mean(1)
        base=score(est['zero']);mu=score(est['mean'])
        doc0={k:dict(zero=ci(1-score(v)/base),mean=ci(1-score(v)/mu))for k,v in est.items()}
        if key=='supported':
            y=cent(x['full'][:4*N].astype(float))
            mse=lambda x:wt@((x[valid]-y[valid])**2).reshape(sel.sum(),-1).mean(1)
            p=np.load(D/'pred.npz')['zero_natural']
            doc0['naturalVsTrainMean']=ci(1-mse(raw)/mse(np.repeat(p,2,axis=0)))
        out[key]=dict(count=int(sel.sum()),result=doc0)
        print(key,sel.sum(),{k:np.round(v['zero']if isinstance(v,dict)else v,4).tolist()for k,v in doc0.items()})
        for k,v in est.items():predictions[key+k]=v[valid]
    np.savez(D/'fit.npz',**predictions);save(D/'fit.json',out)
if __name__=='__main__':analyze();forecast()
