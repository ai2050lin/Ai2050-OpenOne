"""Preregistered error, balanced sign rates and classified counterexamples."""
from p4734_panel import *
def err(x):return ((x-x.mean(-1,keepdims=True))**2).sum(-1)
def stat(y):
    return [float(v)for v in np.quantile(y,[0,.1,.5,.9,1])]
def sign(y,tol=.01):return np.where(abs(y)>tol,np.sign(y),0)
def run(tag):
    check_write(R,1<<28)
    d=R/tag
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    rows=read(R/f'{tag}.json');rr=rows['rows'];idx=np.arange(len(rr))
    a=read(d/'arms.json');s=np.load(d/'scores.npz')
    u=np.load(d/'map.npz');f=np.load(d/'forecast.npz')
    t=s['logits'].astype(float);tokens=s['tokens'][:,:,0];kl=s['kl']
    assert t.shape==(len(a),1179,11)and np.isfinite(t).all()and np.isfinite(kl).all()
    gold=np.array([r['gold']for r in rr]);ref=np.array(rows['cols']).ravel()[gold]
    top=t.argmax(2);ok=(top[0]==gold)&(np.sort(t[0])[:,-1]>np.sort(t[0])[:,-2])
    n=rows['n'];assert n==740
    eligible=np.repeat(ok[:n].reshape(-1,4).all(1),4)
    masks={k:np.array([v['split']==k for v in rr]) for k in ['plant','object','food']}
    masks['eligible']=np.r_[eligible,np.zeros(len(rr)-n,bool)]
    masks['all']=idx<len(idx)-3
    E=err(t-t[:1]);e=dict(zip(a,E));nr=a.index('NR')
    bi=np.random.default_rng(4734).integers(185,size=(10000,185))
    result=dict(tag=tag,units=rows['units'],target=[vocab[i]for i in rows['target']],amp=float(u['scale']),arms=len(a),primary={},strata={})
    for k,x,y in [('damage','NR','delta14'),('constant','deltamean','delta14'),('absolute','fill14','delta14'),('up','NR','up')]:
        v=(e[x]-e[y])[:n].reshape(-1,4).mean(1)
        lo,hi=np.quantile(v[bi].mean(1),[.025/12,1-.025/12])
        result['primary'][k]=[float(v.mean()),float(lo),float(hi)]
    z=u['z'].astype(float);gu=u['gu'].astype(float)
    trouble=[];arr={}
    for j,col in enumerate(rows['target']):
        m=t[:,:,col]-np.delete(t,col,axis=2).mean(-1)
        for side,k in [('clean',0),('hurt',3)]:
            key=side+str(j)
            diff=m[a.index(key+'zero')]-m[k]
            l,h=[m[a.index(key+dose+'p')]-m[a.index(key+dose+'m')]for dose in ['low','high']]
            stable=np.where(sign(l)==sign(h),sign(l),0)
            arr[key]=dict(change=diff,low=l,high=h,stable=stable,z=z[k,:,j],u=gu[k,:,3+j],g=gu[k,:,j])
            for i in np.flatnonzero((stable>0)|(diff*z[k,:,j]<0)&(abs(diff)>.01)):
                trouble.append(dict(i=int(i),unit=rows['units'][j],side=side,text=rr[i]['text'],**{q:float(v[i])for q,v in arr[key].items()}))
    np.savez(R/f'{tag}_signed.npz',**{k+'_'+s:v for k,g in arr.items()for s,v in g.items()})
    write(R/f'{tag}_exceptions.json',trouble)
    for name,b in masks.items():
        rec={'n':int(b.sum()),'arms':{},'cells':[]};result['strata'][name]=rec
        if not b.any():continue
        cut=tokens[0]!=tokens[nr]
        for j,key in enumerate(a):
            wrong=tokens[j]!=tokens[0]
            rec['arms'][key]=dict(E=float(E[j,b].mean()),KL=float(kl[j,b].mean()),color=int((top[j,b]==gold[b]).sum()),first=int((tokens[j,b]==ref[b]).sum()),flip=int(wrong[b].sum()),rescue=int((cut&~wrong&b).sum()),harm=int((~cut&wrong&b).sum()))
        for j in range(3):
            r=arr['clean'+str(j)];v=arr['hurt'+str(j)]
            def count(y):return int((b&y).sum())
            recj=dict(unit=rows['units'][j],up_plus=count(r['u']>0),gate_plus=count(r['g']>0),zero=count(sign(r['change'])==0),agree=count(r['z']*r['change']>0),strongmiss=count((sign(r['change'])*r['z']<0)),reverse=count(r['stable']>0),regular=count(r['stable']<0),hurt_reverse=count(v['stable']>0),up_switch=count(r['u']*v['u']<0),z_switch=count(r['z']*v['z']<0),sens_switch=count(r['stable']*v['stable']<0),both_negative=count((r['stable']==-1)&(v['stable']==-1)&(r['z']*v['z']<0)),delta_sign={},up_pred={},amp_quantiles=stat(r['high'][b]))
            if name in ('plant','object','food'):
                peer=idx^(2 if name=='plant' else 1)
                peer=np.minimum(peer,len(idx)-1)
                recj['pair_switch']=[count(r[k]*r[k][peer]<0)//2 for k in ['u','z','stable']]
            for key in ('mean','0','8','14'):
                pred=f[key][:,67+j]
                bal=[float((pred[g]*r['u'][g]>0).mean()) if g.any() else None for g in [b&(r['u']>0),b&(r['u']<0)]]
                recj['up_pred'][key]=bal
                recj['delta_sign'][key]=count((r['z']-v['z'])*f[key][:,32+j]>0)
            rec['cells'].append(recj)
        diff=z[0,b]-z[3,b]
        rec['delta_relative']=dict()
        for key in ('mean','0','8','14'):
            pred=f[key][b,32:64]
            rec['delta_relative'][key]=float(1-((pred-diff)**2).sum()/(diff**2).sum())
    write(R/f'{tag}_results.json',result)
    print(tag,result['primary'])
    for name,v in result['strata'].items():
        if not v['n']:continue
        print(name,v['n'],'E',np.round([v['arms'][k]['E']for k in ['NR','ctrl','freezeMLP','gate','up','true3','true32','deltamean','delta0','delta8','delta14','fill14']],5))
        if name=='all':print('counts: Up+ gate+ near0 disagreement reverse NRreverse UpFlip ZFlip sensFlip sameNeg',[[r[k]for k in 'up_plus gate_plus zero strongmiss reverse hurt_reverse up_switch z_switch sens_switch both_negative'.split()]for r in v['cells']])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:run(tag)
