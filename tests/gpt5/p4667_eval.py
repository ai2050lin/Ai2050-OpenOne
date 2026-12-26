"""Held-out analysis. Every row is tied to a source object and prompt."""
from p4667_base import *
import csv,sys
panel=read(B/'panel.json')
layers=[20,28,34]
def rms(x):return np.mean(x**2,axis=-1)**.5
def color(x):
    a=x[...,:11]
    return a-a.mean(-1,keepdims=True)
def red(x):return x[...,8]-x[...,4]
def cos(a,b):return float((a*b).sum()/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30))
def gain(y,p,q):return float(1-((y-p)**2).sum()/((y-q)**2).sum())
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)
def groups(j):return [0,1] if j<2 else [2,3,4]
def ci(y,ids):
    ids=np.array([panel[i]['family']for i in ids])
    v=np.array([y[ids==k].mean()for k in sorted(set(ids))])
    m=np.random.default_rng(4667).choice(v,(5000,len(v))).mean(1)
    return [float(v.mean()),*map(float,np.quantile(m,[.025/6,1-.025/6])),len(v)]
def load(tag,phase):
    d=B/(tag[0]+phase)
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    rows=[r for r in read(B/(tag+'.json'))['rows']if r['dev']==(phase=='d')]
    raw=dict(np.load(d/'effects.npz'))
    a,b=raw['clean'].astype(float),raw['bad'].astype(float)
    u=unit(np.load(d/'up.npz')['write'].astype(float))
    e=raw['values'].astype(float)
    ix=raw['names'].tolist()
    def get(k,key,n):
        z=np.stack([e[ix.index(f'D{k}{key}{i}')]for i in range(n)],1)
        return a[:,None]-z if key=='cut'else z-b[:,None]
    data={q:np.stack([get(k,q,3 if q=='rand'else 7)for k in layers],1)for q in ['save','unit','cut','rand']}
    return rows,a,b,u,raw,data
def analyze(tag,phase='t'):
    dd,da,db,du,_,dev=load(tag,'d')
    rows,a,b,u,raw,E=load(tag,phase)
    dr=np.array([v['role'] for v in dd])
    ids,r,f,g=[np.array([o[k] for o in rows])for k in ['i','role','frame','gold']]
    y=a-b;D=E['save'];C=E['cut'];norm=raw['norms'].transpose(2,0,1)
    dest=B/(tag[0]+phase)
    v=np.load(dest/'vocab.npy')
    report=dict(audit=read(dest/'audit.json'),behavior={},frames={},name=tag)
    fixed=np.load(B/(tag[0]+'d')/'freeze.npz')
    Y=np.concatenate([y[:,None],D.reshape(len(y),-1,13)],1)
    truth=np.concatenate([(da-db)[:,None],dev['save'].reshape(len(du),-1,13)],1)
    fmean=fixed['means'][:,[0]+[j+1 for j,x in enumerate(raw['names'])if 'save'in x]].astype(float)
    assert np.allclose(fmean,np.stack([truth[dr==j].mean(0)for j in range(5)]),atol=.00001)
    T=fmean[r]
    avg=np.stack([fmean[groups(j)].mean(0)for j in r])
    prediction=T.copy()
    for j in range(5):
        h=du[dr==j]
        prediction[r==j]+=(u[r==j]@h.T@np.linalg.inv(h@h.T+np.eye(len(h)))@(truth[dr==j]-fmean[j]).reshape(len(h),-1)).reshape(prediction[r==j].shape)
    items=[]
    for frame in ['B','A','pre']:
        valid=(f==frame)&(ids<len(panel))
        out=dict();report['frames'][frame]=out
        out['curve']=raw['trace'][:,valid].mean(1).tolist()
        out['vocab']=[float(v[valid,0].mean()),int((v[valid,1]!=v[valid,2]).sum()),int(valid.sum())]
        out['prediction']={}
        for key,h in [('U',slice(0,1)),('read',slice(1,None))]:
            out['prediction'][key]={}
            for nm,scalar in [('red',red),('color',color)]:
                obs,p,base,adv=[scalar(vv[valid,h])for vv in [Y,T,avg,prediction]]
                out['prediction'][key][nm]=[gain(obs,p,base),gain(obs,p,0),gain(obs,adv,p),cos(p,obs)]
        for j,role in enumerate(roles):
            mask=valid&(r==j)&(g!=None)
            null=(f==frame)&(ids==len(panel))&(r==j)
            sl=slice(11,13) if j==4 else slice(0,11)
            actual=a[mask,sl].argmax(-1);new=b[mask,sl].argmax(-1);gold=g[mask].astype(int)
            unknown=int(a[null,sl][0].argmax())
            stat=[len(actual),int((gold==actual).sum()),int((gold==unknown).sum()),int((gold==new).sum()),int(((actual==gold)&(new!=gold)).sum()),int((actual!=new).sum()),unknown]
            report['behavior'][frame+role]=stat
            if j==4:
                correct=swapped=npair=0
                for pair in read(plants)['pairs']:
                    if pair['panel']!='order':continue
                    names=[o['names'][0]for o in pair['objects']]
                    pairidx=[i for i in np.where(mask)[0]if panel[ids[i]]['name'] in names]
                    if len(pairidx)!=2 or g[pairidx[0]]==g[pairidx[1]]:continue
                    npair+=1;ans=a[pairidx,sl].argmax(-1)
                    correct+=int((ans==g[pairidx]).sum());swapped+=int((ans==g[pairidx][::-1]).sum())
                stat.extend([npair,correct,swapped])
        for dom,subset in [('all',valid),('food',valid&(r<2)),('plant',valid&(r>=2))]:
            h=np.where(subset)[0];z=r[h]
            other=np.array([[float(i!=j and i in groups(j))/(len(groups(j))-1)for i in range(7)]for j in z])
            result={}
            out[dom]=result
            for l,k in enumerate(layers):
                row={};result[str(k)]=row
                for typ in ['save','cut','unit','mag']:
                    m=norm[h,l]if typ=='mag'else rms(color(E[typ][h,l]))
                    diag=m[np.arange(len(h)),z]
                    othermean=(m*other).sum(1)
                    compare=[diag,othermean,m[:,5],m[:,6]]
                    if typ=='unit':compare.append(rms(color(E['rand'][h,l])).mean(-1))
                    row[typ]=dict(levels=[float(c.mean())for c in compare],contrasts=[ci(diag-c,ids[h])for c in compare[1:]])
                delta=color(y[h]);inc=color(D[h,l,z]);reverse=color(C[h,l,z])
                row['function']=[cos(inc,reverse),float((inc*delta).sum()/(delta**2).sum()),gain(delta,inc,0),float((rms(delta-inc)<rms(delta)).mean())]
                if dom=='all':
                    for typ in ['save','unit','cut']:
                        row[typ]['heat']=np.stack([rms(color(E[typ][h[z==j],l])).mean(0)for j in range(5)]).tolist()
                else:
                    m=rms(color(D[h,l]))
                    devmag=rms(color(dev['save'][:,l]))
                    policy=np.stack([devmag[dr==j].mean(0)for j in groups(z[0])])
                    single=int(policy.mean(0).argmax())
                    switch=policy.argmax(1)
                    rr=np.arange(len(h))
                    row['policy']=[single,switch.tolist(),float(m[:,single].mean()),float(m[rr,switch[z-min(z)]].mean()),float(m[rr,z].mean())]
        out['contrast']={}
        for i,j in [(0,1),(2,3),(3,4)]:
            h=np.where(valid&(r==i))[0];q=np.where(valid&(r==j))[0]
            assert np.array_equal(ids[h],ids[q])
            p=np.where((f=='A')&(r==i)&(ids<len(panel)))[0]
            t=np.where((f=='A')&(r==j)&(ids<len(panel)))[0]
            aa,bb=red(Y[h]-Y[q]),red(Y[p]-Y[t])
            mn=red(T[h]-T[q])
            out['contrast'][roles[i]]=[cos(aa[:,1:],bb[:,1:]),cos((aa-mn)[:,1:],(bb-mn)[:,1:]),cos(aa[:,:1],bb[:,:1]),int(((red(y[h])*red(y[q]))<0).sum()),len(h),float(np.mean(abs(aa[:,0])))]
        for h in np.where(valid)[0]:
            sl=slice(11,13)if r[h]==4 else slice(11)
            items.append([panel[ids[h]]['name'],roles[r[h]],frame,g[h],a[h,sl].argmax(),b[h,sl].argmax(),red(a[h]),red(y[h]),y[h,12]-y[h,11],*red(D[h]).flatten(),*(D[h,...,12]-D[h,...,11]).flatten()])
    with open(B/(tag+phase+'.csv'),'w',newline='',encoding='utf-8-sig')as fi:
        w=csv.writer(fi)
        w.writerow(['item','question','frame','truth','native','damaged','mRG','U_RG','U_order']+[f'{axis}_B{k}_{name}'for axis in ['RG','order'] for k in layers for name in roles+['common','active']])
        w.writerows(items)
    write(B/(tag+phase+'.json'),report)
if __name__=='__main__':
    check_write(B,1<<28)
    for tag in sys.argv[1:]:analyze(tag)
