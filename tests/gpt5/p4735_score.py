"""P4735 registered endpoints and sign-balanced readout."""
from p4735_panel import *
def sq(x):return (x*x).sum(-1)
def E(t):
    x=t-t[:1]
    return sq(x-x.mean(-1,keepdims=True))
def gain(d,y):return float(1-sq(d-y).sum()/sq(y).sum()) if sq(y).sum()>0 else None
def stable(v):
    return np.where((v>.01).all(0),1,np.where((v<-.01).all(0),-1,0))
def align(t,col):return t[...,col]-np.delete(t,col,axis=-1).mean(-1)
def score(tag):
    d=R/tag;doc=read(R/f'{tag}.json');rr=doc['rows'];n=1280
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    s=np.load(d/'scores.npz');u=np.load(d/'map.npz');f=np.load(d/'forecast.npz')
    gu=u['gu'].astype(float);z=u['z'].astype(float);a=read(d/'arms.json')
    t=s['logits'].astype(float);top=s['tokens'][:,:,0];y=t.argmax(-1)
    assert t.shape==(len(a),1328,11) and np.isfinite(t).all()and np.isfinite(s['kl']).all()
    gold=np.array([r['gold']for r in rr]);ref=np.array(doc['cols']).ravel()[gold]
    e=E(t);errs=dict(zip(a,e));ok=(y[0]==gold)&(np.sort(t[0])[:,-1]>np.sort(t[0])[:,-2])
    ii=np.arange(len(rr));diag=np.isin(ii%4,[0,3]);new=ii<n
    both=np.repeat(ok.reshape(-1,4)[:,[0,3]].all(1),4);allok=np.repeat(ok.reshape(-1,4).all(1),4)
    sets=dict(all=new,original=new&diag,cross=new&~diag,both=new&both,qualified=new&allok,anchors=~new)
    for j in range(4):sets[str(j)]=new&(ii%4==j)
    rec=dict(tag=tag,arms=len(a),primary={},sets={},units=doc['units'],balanced=[])
    bi=np.random.default_rng(4735).integers(320,size=(10000,320))
    for arm in ('NR','common','wrong','direct'):
        diff=(errs[arm][:n]-errs['joint14'][:n]).reshape(-1,4).mean(-1)
        lo,hi=np.quantile(diff[bi].mean(1),[.025/12,1-.025/12])
        rec['primary'][arm]=[float(diff.mean()),float(lo),float(hi)]
    cut=top[0]!=top[1];dz=z[0]-z[1]
    for key,b in sets.items():
        stats={};r=dict(n=int(b.sum()),arms=stats);rec['sets'][key]=r
        if not b.any():continue
        for j,lab in enumerate(a):
            change=top[j]!=top[0]
            stats[lab]=dict(E=float(e[j,b].mean()),KL=float(s['kl'][j,b].mean()),flip=int(change[b].sum()),saved=int((cut&~change&b).sum()),hurt=int((~cut&change&b).sum()),correct=int((y[j,b]==gold[b]).sum()),first=int((top[j,b]==ref[b]).sum()))
        r['gain']={}
        for l in ('0','8','14'):
            pred=f['D'+l][:,:32]+f['C'][:,:32]
            r['gain'][l]=gain(pred[b],dz[b])
        def center(x):return x-x.mean(0,keepdims=True)
        x=pred[b];v=dz[b]
        r['within_template']=gain(np.concatenate([center(x[ii[b]%4==c])for c in np.unique(ii[b]%4)]),np.concatenate([center(v[ii[b]%4==c])for c in np.unique(ii[b]%4)]))
    bal={}
    for j in range(3):
        vals=gu[:,:,3+j];rng=np.random.default_rng(4735+j);sel=[]
        for frame in range(4):
            v=new&(ii%4==frame)
            plus=ii[v&(vals[0]>0)];minus=ii[v&(vals[0]<0)]
            m=min(len(plus),len(minus))
            sel.extend(rng.choice(plus,m,replace=False));sel.extend(rng.choice(minus,m,replace=False))
        sel=np.array(sel,dtype=int)
        bal[str(j)]=sel
        r=dict(n=int(len(sel)),plus=int((vals[0,:n]>0).sum()),unit=doc['units'][j],unique=len(set(sel//4)),sets={})
        for name,ix in [('balanced',sel),('all',ii[:n]),('qualified',ii[new&allok])]:
            if not len(ix):continue
            out=dict(sign={},causal={});r['sets'][name]=out
            v=vals[0,ix];loss=(vals[1,ix]-v)**2;flip=vals[1,ix]*v<0
            for key in ['C','0','8','14','plain']:
                p=(f['C'] if key=='C' else f['plain'] if key=='plain' else f['C']+f['D'+key])[ix,32+j]
                out['sign'][key]=dict(accuracy=float((p*v>0).mean()),rmse=float(np.sqrt(((p-v)**2).mean())))
            for k,label in enumerate(a[:len(vals)]):
                w=vals[k,ix];bad=w*v<0
                out['causal'][label]=dict(flip=int(bad.sum()),saved=int((flip&~bad).sum()),hurt=int((~flip&bad).sum()),up_gain=float(1-((w-v)**2).sum()/loss.sum()) if loss.sum()>0 else None,E=float(e[k,ix].mean()))
        rec['balanced'].append(r)
    write(R/f'{tag}_balance.json',{k:v.tolist()for k,v in bal.items()})
    col=doc['target'][2 if tag=='glm' else 0];ms=align(t[-5:],col)
    flow=np.stack([ms[2]-ms[1],ms[4]-ms[3]])
    rev=stable(flow).reshape(-1,4);rec['orient']=dict(pos=int((rev[:320]>0).sum()),neg=int((rev[:320]<0).sum()),flip=int((rev[:320,0]*rev[:320,3]<0).sum()))
    np.savez(R/f'{tag}_endpoint.npz',s=flow,E=e,ok=ok)
    write(R/f'{tag}_results.json',rec)
    print(tag,rec['primary'],rec['orient'])
    for key in ['all','original','cross','qualified']:
        r=rec['sets'][key]
        if r['n']: print(key,r['n'],np.round([r['arms'][k]['E']for k in ['NR','common','individual','joint0','joint8','joint14','wrong','direct','true']],5),round(r['within_template'],3))
    for r in rec['balanced']:
        if not r['n']:print('unbalanced',r['unit']);continue
        b=r['sets']['balanced'];print(r['unit'],r['n'],np.round([q['accuracy']for q in b['sign'].values()],3),[(k,v['flip'],round(v['up_gain'],3))for k,v in b['causal'].items()if k in ['NR','head','mlp','both','ctrl']])
if __name__=='__main__':
    for t in sys.argv[1:]or MODELS:score(t)
