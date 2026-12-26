from p4615_score import *
import csv,hashlib
def rescue():
    d=good(T/'rescue1')
    a=read(d/'design.json')['arms']
    y=np.load(d/'scores.npy').astype(float)
    l=(centers(y-y[:1])**2).mean(-1)
    flip=y.argmax(-1)!=y[0].argmax(-1)
    ok=np.array(read(T/'causal.json')['ok'])[12:]
    data={}
    for tag,use in [('all',np.ones(20,bool)),('pass',ok)]:
        z=l[:,:,use].reshape(len(a),2,-1,2,2).mean((1,4))
        info={k:dict(mse=ci(z[i]),mean=ci(z[i].mean(1)),flips=int(flip[i][:,use].sum()))for i,k in enumerate(a)}
        for i,j in [(1,3),(7,6),(9,8),(4,8),(11,8),(4,6)]:
            info[a[i]+'-'+a[j]]=dict(forms=ci(z[i]-z[j]),mean=ci((z[i]-z[j]).mean(1)))
        data[tag]=info
    write(T/'rescue.json',data)
    print([(k,np.round(v['mean'],6).tolist())for k,v in data['all'].items()])
    print(data['all']['wrongAlias-alias'])
def audit():
    lock=read(T/'locked.json')
    root=Path(__file__).parent;checks={}
    for k,h in lock['hashes'].items():assert sha(ROOT/k)==h
    for tag,file in [('trace1','trace'),('causal1','causal'),('joint1','joint'),('rescue1','rescue')]:
        d=good(T/tag);p=read(d/'plan.json')
        assert p['seal']==sha(T/'seal.json')
        for k in ['base',file]+(['causal']if tag=='joint1'else []):
            u=root/f'p4615_{k}.py';assert sha(u)==p['code'][u.name]
        if tag!='trace1':
            assert read(d/'design.json')['lock']==sha(T/'locked.json') and p['start']>lock['time']
        checks[tag]=read(d/'check.json')
    test=set(range(48,128))|set(range(176,256));assert test.isdisjoint(lock['train'])
    fc=read(T/'groups.json')
    for j,v in fc.items():
        for key in ['active','random']:
            assert not (set(v[key])&set(v['candidate']))
            assert len(set(v[key]))==len(set(v['candidate']))==(128 if int(j)<14 else 2)
    kerr=[]
    for tag,ng in [('qwen','qg2'),('glm','gg1')]:
        k=np.load(R/ng/'predict.npz')['metrics'][:,0].astype(float)
        r=np.load(T/(tag+'_kernel.npz'))
        for i,(a,b) in enumerate([(0,6),(1,7),(12,14),(3,9),(4,10),(13,15)]):
            for j,(c,d) in enumerate([(0,6),(1,7),(12,14),(3,9),(4,10),(13,15)]):
                val=(k[:,:,a,c]-k[:,:,a,d]-k[:,:,b,c]+k[:,:,b,d])/4
                kerr.append(float(abs(val-r['T'][:,:,i,j]).max()))
    assert max(kerr)<1e-6
    y=np.load(T/'causal1/scores.npy').astype(float)
    a=np.load(T/'joint1/scores.npy').astype(float);cd=np.load(T/'CD.npz')
    arms=read(T/'causal1/design.json')['arms'];dr=[]
    for i,name in enumerate(cd['names']):
        for j,r in enumerate(pairs[12:]):
            target=r['new']
            def score(x):
                return x[...,target]-np.delete(x,target,-1).max(-1)
            b=score(y[arms.index(name),:,12+j])
            for h in [0,1]:
                for f in [0,1]:
                    change=score(a[i,:,j,:,h])-b
                    v=(change[:,2*f+h]-change[:,2*f+1-h])/2
                    dr.append(abs(v-cd['d'][i,:,j,f,h]).max())
    assert max(dr)<1e-7
    loss=np.var(y-y[0],axis=-1)[:,:,12:].mean((1,2,3))
    ref=read(T/'causal.json')['fit']['held']['effects']
    assert np.allclose(loss,[ref[k]['mse'][0] for k in arms])
    write(T/'audit.json',dict(inputs=checks,nT=len(kerr)*128,maxT=max(kerr),nD=len(dr)*2,maxD=float(max(dr)),mse=len(loss),holdout=160))
    print(read(T/'audit.json'))
if __name__=='__main__':
    check_write(T,1<<23)
    rescue();audit()
