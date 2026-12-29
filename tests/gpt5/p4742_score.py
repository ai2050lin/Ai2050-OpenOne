"""P4742: confirmatory paired scores and diagnostic readouts."""
from p4742_panel import *
from tools.power_analysis import check_phase
import json
from pathlib import Path
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def dot(x,y):return (x*y).sum(-1)
def sq(x):return dot(x,x)
def order(x):
    a,b=np.triu_indices(x.shape[1],1)
    return np.sign(x[:,a]-x[:,b])
def rank(x,y):return .5+.5*(order(x)*order(y)).mean(-1)
def margin(x):return np.diff(np.sort(x)[:,-2:],axis=1)[:,0]
def win(x):return x.argmax(1)
def mse(x):return sq(center(x))/5
def detail(x,y):
    a,b=np.argsort(y)[:,-2:].T
    j=np.arange(len(x))
    return dict(rank=rank(x,y).mean(),win=int((win(x)==win(y)).sum()),top2=int((np.argsort(x)[:,-2:]==np.argsort(y)[:,-2:]).all(1).sum()),
                med=np.median(margin(x)),mae=abs(margin(x)-margin(y)).mean(),mae4=abs(4*margin(x)-margin(y)).mean(),
                true_pair_rate=(x[j,b]>x[j,a]).mean(),true_pair_mae=abs(x[j,b]-x[j,a]-margin(y)).mean(),
                rmse=np.sqrt(mse(x-y).mean()))
def boot(z):
    z=np.array(z).reshape(-1,8).mean(1)
    rng=np.random.default_rng(4742)
    v=(z[rng.integers(192,size=(10000,192))].sum(1)+z[rng.integers(192,392,(10000,200))].sum(1))/392
    lo,hi=np.quantile(v,[.025/12,1-.025/12])
    return dict(mean=z.mean(),lo=lo,hi=hi,passed=bool(lo>0),better=int((z>0).sum()))
def score(tag):
    folder=R/tag
    for key,val in read(folder/'done.json').items():assert sha(folder/key)==val
    assert sha(folder/'early.npz')==read(folder/'early.json')['sha']
    doc=read(R/(tag+'.json'));rows=doc['rows'];n=len(rows);i=np.arange(n)
    def delta(x):return x-x[i^4]
    def pair(x):return x.reshape(-1,8).all(1).repeat(8)
    def pieces(r):return {r['ids'][q]for q in r['N']}
    idx=np.array([x['gold']for x in rows])
    no_share=pair(np.array([pieces(r).isdisjoint(pieces(rows[k^2])|pieces(rows[k^6])) for k,r in enumerate(rows)]))
    equal=pair(np.array([len(r['N'])==len(rows[k^4]['N'])for k,r in enumerate(rows)]))
    same=pair(np.array([r['family']==rows[k^4]['family'] for k,r in enumerate(rows)]))
    clean=pair(np.array([not any(c in r['name'].lower()for c in vocab[:11])for r in rows]))
    plant=i>=1536
    m=np.load(folder/'map.npz');f=np.load(folder/'suffix.npz');e=np.load(folder/'early.npz')
    out=np.load(folder/'scores.npz');labels=read(folder/'arms.json')
    raw=out['logits'].astype(float);assert np.isfinite(raw).all()
    L=dict(zip(labels,center(raw)));Y=L['D'];nat=L['nat']
    ok=pair(win(nat)==idx)
    token=out['tokens'][0,:,0];free=token==np.array(doc['cols'])[:11,0][idx]
    allmask=i>=0
    groups=dict(all=allmask,daily=~plant,botanical=plant,disjoint=no_share,
                dailyClean=(~plant)&same&no_share,plantClean=plant&clean&no_share,equal=equal,qualified=ok,
                qualifiedClean=ok&clean&same&no_share,qualifiedEqual=ok&equal&no_share,free=pair(free))
    pred={str(k):e['p'+str(k)]for k in [0,8,14]}
    p=pred['14'];a=margin(Y);b=margin(p)
    err={key:mse(v-nat) for key,v in L.items()}
    main=dict(order=boot(rank(p,Y)-rank(pred['0'],Y)),scale=boot(abs(a-b)-abs(a-4*b)),
              new=boot(err['dropLate']-err['dropEarly']),alias=boot(err['aliasWrong']-err['alias']))
    stats=dict(main=main,power=check_phase(.2,392,1,.05/12),audit=read(folder/'audit.json'),
               target=int(m['idx'][int(m['j'])]),step=float(m['half']),early={k:detail(v,Y)for k,v in pred.items()},
               Dmedian=np.median(a),Dnat=detail(Y,nat),free=int(free.sum()),eligible=int(ok.sum()//8),
               gold=int((win(nat)==idx).sum()),maskFrames=[int(((win(nat)==idx)&(i%4==t)).sum())for t in range(4)])
    stats['within']={}
    for key,v in pred.items():
        stats['within'][key]=dict(skill=1-sq(delta(v-Y)).sum()/sq(delta(Y)).sum(),cos=dot(unit(delta(v)),unit(delta(Y))).mean(),
                 near=int(((a<=.5)&(win(v)==win(Y))).sum()),nearN=int((a<=.5).sum()))
    stats['cross']={}
    without=np.arange(11)[None]!=idx[:,None]
    for name,sel in groups.items():
        if not sel.any():continue
        den=err['dropLate'][sel].mean()
        o=dict(pairs=int(sel.sum()//8),late=den,early=err['dropEarly'][sel].mean(),mid=err['mid'][sel].mean(),
               both_result=int((win(nat)[sel]==idx[sel]).sum()))
        for k in ['alias','aliasWrong','frame','frameWrong']:
            tmp=(L[k]-nat)[without].reshape(n,-1)
            ref=(L['dropLate']-nat)[without].reshape(n,-1)
            o[k]=1-err[k][sel].mean()/den
            o[k+'NoGold']=1-sq(center(tmp[sel])).sum()/sq(center(ref[sel])).sum()
            o[k+'Win']=int((win(nat)[sel]==win(L[k])[sel]).sum())
        o['dropWin']=int((win(nat)[sel]==win(L['dropLate'])[sel]).sum())
        o['raw']=err['alias'][sel].mean()
        o['wrong']=err['aliasWrong'][sel].mean()
        stats['cross'][name]=o
    stats['vsOmit']=boot(err['dropLate']-err['alias'])
    stats['vsOmitFrame']=boot(err['dropLate']-err['frame'])
    end=doc['model']['blocks'];at=end-6
    stats['continuity']={}
    for k in [0,8,14,20,at,at+1]:
        x=e['hs'+str(k)][-1]if k<14 else m['h'+str(k)]
        X=delta(x.astype(float));angle=dot(unit(X),unit(X[i^2]));angle2=dot(unit(X),unit(X[i^1]))
        stats['continuity'][str(k)]=dict(medianNorm=np.median(np.sqrt(sq(X))),angleDaily=angle[~plant].mean(),
                    anglePlant=angle[plant].mean(),angleFrame=angle2.mean(),angleClean=angle[no_share].mean(),
                    nonzero=int((sq(X)>0).sum()))
    l=f['lens'].astype(float);assert len(l)==end-11
    stats['lens']={str(k):detail(v,nat) for k,v in zip([0,8,*range(14,end+1)],l)}
    path=m['path'].astype(float);j=int(m['j']);gu=m['gu'][0].astype(float);z=m['z'][0].astype(float)
    g,v=gu.T
    G=delta(g)*(v+v[i^4])/2;V=delta(v)*(g+g[i^4])/2
    def share(x,y):return float((x*y).sum()/np.maximum((y*y).sum(),1e-12))
    def split(L):
        y=delta(L['nat']);b=delta(L['both'])
        g,u=delta(L['gate']),delta(L['up'])
        gate=(y-g+u-b)*.5
        up=(y-u+g-b)*.5
        return dict(gate=share(gate,y),up=share(up,y),rest=share(b,y),
              interaction=share(y+b-g-u,y),effectRMS=np.sqrt(np.mean(mse(y-b))),
              rmseG=np.sqrt(np.mean(mse(y-g))),rmseU=np.sqrt(np.mean(mse(y-u))),
              gateOfEffect=share(gate,y-b),upOfEffect=share(up,y-b),baseRMS=np.sqrt(np.mean(mse(y))))
    def slope(y):return center((y[1]-y[2])/(2*float(m['half'])))
    sl={'nat':slope(raw[4:7]),'gate':slope(f['g'].astype(float)),'up':slope(f['u'].astype(float)),'both':slope(f['both'].astype(float))}
    stats['targetSplit']=split(L);stats['suffixSplit']=split(sl)
    stats['GU']=dict(gate=share(G,delta(z)),up=share(V,delta(z)),oppose=float((G*V<0).mean()),
                    deltaRMS=np.sqrt(np.mean(delta(z)**2)),gateRMS=np.sqrt(np.mean(G**2)),upRMS=np.sqrt(np.mean(V**2)))
    stats['path']={}
    for col,key in [(j,'gate'),(j+3,'up')]:
        terminal=path[-1,:,col]+path[-1,:,6+col]
        a=path[0,:,col]
        att=path[:,:,6+col];mlp=path[:-1,:,12+col]
        errmax=abs(terminal-a-att.sum(0)-mlp.sum(0)).max()
        rms=path[-1,:,-1]
        actual=terminal/rms
        if key=='gate':actual=actual/(1+np.exp(-actual))
        side=abs(actual-(g if key=='gate'else v)).max()
        assert max(errmax,side)<.01
        pieces0=np.stack([a,att.sum(0),mlp.sum(0)])
        stats['path'][key]=dict(maxerr=errmax,actualErr=side,hs14=share(delta(a),delta(terminal)),
               att=share(delta(att.sum(0)),delta(terminal)),mlp=share(delta(mlp.sum(0)),delta(terminal)),
               perB=[[14+k,share(delta(t),delta(terminal)),share(delta(mlp[k]),delta(terminal))if k<len(mlp)else None]for k,t in enumerate(att)],
               sample=[*pieces0[:,0],terminal[0],rms[0],actual[0]])
    s0=stats['sample']={}
    for a0 in [0,2,4,6]:
        s0[str(a0)]={'raw':{k:raw[labels.index(k),a0].tolist()for k in ['nat','D','dropLate','alias','aliasWrong','gate','up','both']},
                     'pred':p[a0].tolist(),'gu':gu[a0].tolist(),'z':z[a0],'token':int(token[a0]),
                     'err':{k:err[k][a0]for k in ['dropEarly','dropLate','alias','aliasWrong']}}
    stats['audit']['replayLens']=float(abs(center(l[-1])-nat).max())
    stats['audit']['pairIdentity']=float(abs(delta(z)-G-V).max())
    assert max(stats['audit'].values())<.01
    write(R/f'{tag}_metrics.json',stats)
    print(tag,stats['main'],stats['GU'],stats['suffixSplit'])
    return stats
if __name__=='__main__':
    for key in sys.argv[1:]or MODELS:score(key)
