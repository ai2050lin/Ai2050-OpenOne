from p4631_predict import *
from functools import lru_cache
@lru_cache(None)
def boot(n):
    return np.random.default_rng(4631).integers(n,size=(5000,n))
def pack(v,f):
    v=np.asarray(v,dtype=float)
    return np.stack([v[np.array(f)==g].mean(0) for g in sorted(set(f))])
def ci(v,f,a=.05,base=None):
    x=pack(v,f);ix=boot(len(x))
    y=x[ix].mean(1);m=x.mean(0)
    if base is not None:
        w=pack(base,f)
        y=1-y/w[ix].mean(1).clip(1e-18);m=1-m/w.mean(0).clip(1e-18)
    return np.stack([m,*np.quantile(y,[a/2,1-a/2],axis=0)],-1).round(6).tolist()
def mse(x):return np.square(x).reshape(len(x),-1).mean(1)
def summary(y,pp,rescue):
    # pairs, contexts, side, mask, candidates
    f=[p['group'] for p in pp]
    lab=np.array([[q['truth'] for q in p['objects']]for p in pp])
    pred=y.argmax(-1)
    C=y-y.mean(-1,keepdims=True)
    gap=C[:,:,0]-C[:,:,1]
    loss=np.square(gap-gap[:,:,:1]).mean((1,3))
    z=dict(n=len(f),groups=len(set(f)),gap_power=pack(np.square(gap).mean((1,3)),f).mean(0).tolist(),
           mse=pack(loss,f).mean(0).tolist(),switch=ci((pred!=pred[:,:,:,:1]).mean((1,2)),f))
    if rescue:
        z.update(recover=ci(loss,f,base=loss[:,1:2]))
        for j in [2,4,5,6]:
            z['alias_vs_'+str(j)]=ci(loss[:,3]-loss[:,j],f)
    else:
        a=gap[:,:,0]-gap[:,:,2]-gap[:,:,4]+gap[:,:,6]
        b=gap[:,:,1]-gap[:,:,3]-gap[:,:,5]+gap[:,:,7]
        z.update(KV=ci(mse(a),f),NKV=ci(mse(a-b),f),NafterKV=ci(mse(gap[:,:,6]-gap[:,:,7]),f),
                 KminusVdamage=ci(loss[:,2]-loss[:,4],f))
    if pp[0]['panel']=='protect':
        z['damage']=((pred!=lab[:,None,:,None])&(pred[:,:,:,:1]==lab[:,None,:,None])).sum((0,1,2)).tolist()
        z['eligible']=int((pred[:,:,:,0]==lab[:,None,:]).sum())
    if pp[0].get('skip'):return z
    z['hit']=ci((pred==lab[:,None,:,None]).mean((1,2)),f)
    if (lab[:,0]==lab[:,1]).all():return z
    w=np.eye(y.shape[-1])[lab]
    margin=(y*(w-w[:,::-1])[:,None,:,None,:]).sum(-1)
    S=margin.mean((1,2))
    z.update(S=ci(S,f),both=ci((margin>0).all(2).mean(1),f),lossN=ci(S[:,0]-S[:,1],f,.05/3),values=S.round(6).tolist())
    if not rescue:
        z.update(KminusV=ci(S[:,2]-S[:,4],f,.05/3),I=ci(S[:,0]-S[:,2]-S[:,4]+S[:,6],f),
                 three=ci(S[:,0]-S[:,2]-S[:,4]+S[:,6]-S[:,1]+S[:,3]+S[:,5]-S[:,7],f))
    return z
def predict(test,d):
    n=33;sel=mlpanel(d,'dual')
    assert sel==list(range(n*24))
    f=[p['group'] for p in d['pairs'][:n]]
    vals=arrays(test)[:n*24].reshape(n,2,2,3,2,8,-1).astype(float)
    truth=vals[:,:,:,:,0]-vals[:,:,:,:,1]
    data=dict(np.load(B/'forecast.npz'))
    result={}
    for task in range(3):
        def target(d):
            y=d[:,:,:,task]
            ab=y[...,1]-y[...,9] if task<2 else y[...,11]-y[...,12]
            q=y[...,15:]
            v=y[...,:11] if task<2 else y[...,11:13]
            v=v-v.mean(-1,keepdims=True)
            return [ab[...,1:]-ab[...,:1],ab[...,0],q[...,0,:],q[...,1:,:]-q[...,:1,:],v[...,0,:],v[...,1:,:]-v[...,:1,:]]
        ref=target(truth)
        for cross in (0,1):
            for model in ['word','0','8','14']:
                y=data['d'+model][cross].astype(float);hat=target(y)
                w=target(data['dword'][cross].astype(float))
                acc={}
                unseen=np.array([x not in {p['group']for p in d['pairs'] if p['panel']=='fit'} for x in f])
                for name,u,b,h in zip(['signed','natural','mass','mass_change','vector','vector_change'],ref,w,hat):
                    v=mse(u-h);base=mse(u)
                    a=.05/3 if name=='signed' else .05
                    acc[name]=dict(gain=ci(v,f,a,base),word=ci(v,f,a,mse(u-b)),directions=[ci(mse((u-h)[:,i]),f,a,mse(u[:,i]))for i in range(2)])
                    acc[name]['unseen']=ci(v[unseen],np.array(f)[unseen],a,base[unseen])
                p=data['m'+model][cross][:,:,:,task,:]+np.zeros_like(y[:,:,:,task,:,:15])
                pred=np.stack([p+y[:,:,:,task,:,:15]/2,p-y[:,:,:,task,:,:15]/2],3)
                sl=slice(11) if task<2 else slice(11,13)
                acc['agree']=ci((pred[...,sl].argmax(-1)==vals[:,:,:,task,:,:,sl].argmax(-1)).mean((1,2,3)),f)
                result[f'{task}/{cross}/{model}']=acc
    return result

def main():
    check_write(B,1<<30)
    d=read(B/'design.json')
    for k,h in read(B/'lock.json').items():assert sha(B/k)==h
    test=valid('test1')
    for phase in ['fit2','test1']:
        print(phase,read(valid(phase)/'checks.json'))
    out=dict(prediction=predict(test,d))
    for stage in ['test1','rescue1']:
        if not (B/stage/'done.json').exists():continue
        path=valid(stage)
        res=stage=='rescue1'
        ix=read(path/'audit.json')['ix'];rr=[d['rows'][i]for i in ix]
        obs=np.load(path/'y.npy').transpose(1,0,2).astype(float)
        panels={}
        def pick(key,tags,form,task,pre=(0,1),fresh=False,strict=False):
            sel=[i for i,r in enumerate(rr) if r['form']==form and r['k']==task and r['pre'] in pre and (p:=d['pairs'][r['pair']])['panel'] in tags and (not fresh or not p['seen'])]
            pp=[d['pairs'][rr[i]['pair']]for i in sel[::2*len(pre)]]
            y=obs[sel].reshape(len(pp),len(pre),2,len(obs[0]),15)
            if strict:
                pat='rhod|lemmon|frost|ashy|marron|plum|ginger|cherry' if not task else 'foli|phyll|lob|zyg|dichot|divis|dissect|partit|ternat'
                keep=[not any(re.search(pat,z.lower())for o in p['objects']for z in o['names'])for p in pp]
                y=y[keep]
                sel=np.asarray(sel).reshape(len(pp),-1)[keep].flatten().tolist()
                pp=[p for p,ok in zip(pp,keep)if ok]
            if tags==['dual'] and task:
                # Unlabelled leaf questions measure responses only.
                pp=[dict(p,skip=True)for p in pp]
            sl=[slice(11),slice(11),slice(11,13),slice(13,15)][task]
            panels[key]=summary(y[...,sl],pp,res)
            if not res:
                c=y[...,sl];c=c-c.mean(-1,keepdims=True)
                z=c[:,:,:,6]-c[:,:,:,7]
                ratio=mse(z.mean(2))/mse(z).clip(1e-18)
                panels[key]['mean_share_67']=ci(ratio,[p['group']for p in pp])
                panels[key]['pooled_mean_share_67']=float(mse(z.mean(2)).mean()/mse(z).mean())
                a=np.load(path/'mass.npy',mmap_mode='r')[:,:,sel,:].reshape(26,8,len(pp),len(pre),2,40)
                delta=a[:,:,:,:,0]-a[:,:,:,:,1]
                panels[key]['layers']=np.sqrt((delta**2).mean((2,3,4))).round(6).tolist()
        if not res:
            for tag,k in [('order',2),('type',3)]:
                pick(tag,[tag],0,k)
                pick(tag+'_new',[tag],0,k,fresh=True)
                pick(tag+'_strict',[tag],0,k,strict=True)
            pick('flower',['dual','single'],0,0)
            pick('flower_strict',['dual','single'],0,0,strict=True)
            for p in [0,1]:pick('flower'+str(p),['dual','single'],0,0,[p])
        for form in range(2):
            pick('protect'+str(form),['protect'],form,0)
            for k in range(3):
                key=f'd{form}{k}'
                pick(key,['dual'],form,k)
                for p in range(2):pick(key+str(p),['dual'],form,k,[p])
        out[stage]=panels
    write(B/('results.json' if 'rescue1'in out else 'prelim.json'),out)
    for k in ['flower','order','type']:
        p=out['test1'][k]
        print(k,p['n'],p['groups'],p['S'][0],p['KminusV'],p['lossN'])
    print('hs14',out['prediction']['0/1/14']['signed'])
if __name__=='__main__':main()
