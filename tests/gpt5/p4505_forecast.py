"""Leave an entire family out. Predict shared residual only with unedited prefixes, no answer features."""
from p4505_base import *
import p4505_repair as rp,p4505_compare as cp,p4499_field as history,p4501_field as field
ROOT=BASE/'forecast';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='5e60bdac46c57726014c0806ae56b233a01e0911623e3f43208b1cfc3a15ed04'
MODELS=['mean','length','embed','state23','suffixK','joint']
def prior():prior05();checkmod(cp,PAR);checkmod(rp,cp.PAR)
def design():
    return plan05(__file__,'forecast','按科留出预测修正后两物种的共同误差，检验是否能修复单题',
      '若共同误差仅受词形或天然后文背景调节，未干预状态应能提前预测该偏差并改善首位。',
      '沿用 P4501 物名原生场和 P4499 后文旋转 K。只在训练科拟合整段交换减物名段交换的两物种均值，按问法部位名型分层。留出科不用测试答案、干预分数或均值作特征。',
      'Exposed LOFO all 44 families. Each row pair mean, separate register, part, endpoint, frame and precision. '
      'Ridge lambda .2 with intercept. Compare mean, token length and overlap, unit mean and abs difference '
      'of token averages at hs0 and hs23, native post-name K at B28/B30, equal blend. '
      'Require R>.1 lower>0 and gain>=.05 lower>0 over mean and lexical on predicting common response '
      'and both endpoints, both frames and precisions. Post hoc adding forecast to observed partial N must '
      'improve held single-response R >=.02 lower>0 and reduce top errors in both conditions. No factual claims. '
      '4000 family bootstrap seed4475. CPU900s 72MiB.',dict(parent=PAR,models=MODELS,alpha=.2),
      ['p4505_'+k+'.py' for k in ['routing','bank','repair','compare']])
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)
def features(q):
    rows=testrows(q);ids=[tuple(r['ids'][i] for i in r['spans']['N']) for r in rows]
    n=np.array(list(map(len,ids)));idx=np.arange(N)^2
    f=np.array([len(set(a)&set(ids[j]))/len(set(a)|set(ids[j])) for a,j in zip(ids,idx)])
    x=dict(length=np.stack([(n+n[idx])/20,abs(n-n[idx])/10,f],1))
    keep,ix,si,t,m=geom01(q)
    need(np.array_equal(keep[DEV//2:]-DEV,np.flatnonzero(np.arange(N)%8<4)),'name layout')
    for k,level in [('embed',0),('state23',46)]:
        z=f64(field.state(level));a=np.add.reduceat(z,np.r_[0,np.cumsum(m)[:-1]],axis=0)/m[:,None]
        a=a[DEV//2:].reshape(170,4,-1)
        x[k]=np.repeat(a[:,None],2,axis=1).reshape(N,-1)
        del z
    x['suffixK']=[]
    for l in [28,30]:
        keys=f64(np.load(history.D/f'keys{l}.npy'))
        x['suffixK'].append(np.stack([keys[i,64-len(r['ids'])+max(r['spans']['N'])+1:-1].mean(0) for i,r in enumerate(rows)]))
        del keys
    x['suffixK']=np.hstack(x['suffixK'])
    for k in MODELS[2:5]:
        a=unit(x[k]);x[k]=np.hstack((unit(a+a[idx]),unit(abs(a-a[idx]))))
    for v in x.values():need(np.array_equal(v,v[idx]) and np.isfinite(v).all(),'symmetric')
    return x
def weights(f,x):
    kernels={}
    for k,b in x.items():
        u=unit(b);kernels[k]=u@u.T
    kernels['joint']=sum(kernels.values())/4
    for name in MODELS:
        w=np.zeros((85,85))
        for fam0 in np.unique(f):
            i=np.flatnonzero(f==fam0);j=np.flatnonzero(f!=fam0);m=len(j)
            if name=='mean':w[np.ix_(i,j)]=1/m;continue
            gram=kernels[name]
            # Center kernel using training-only mean. Fit an unpenalized intercept.
            a=gram[np.ix_(j,j)];b=gram[np.ix_(i,j)]
            def centerK(z):return z-z.mean(1,keepdims=True)-a.mean(0,keepdims=True)+a.mean()
            w[np.ix_(i,j)]=np.linalg.solve(centerK(a)+np.eye(m)*.2,centerK(b).T).T+1/m
        need(np.allclose(w.sum(1),1) and not w[f[:,None]==f[None,:]].any(),'held labels')
        yield w
def run(q,s):
    save99(D,q,PAR);raw=features(q);f=fam(q);logs=cpu_log(D)
    z=rp.merged();pred={}
    for j,mode in enumerate(['native','tail32']):
        a,n,_,c=cp.slices05(center(z[mode]),0);y=pairmean(c-n)
        p=np.zeros((6,N,2,11))
        for k in [0,1,4,5]:
            for h in [0,680]:
                idx=np.arange(85)*8+k+h
                for r,w in enumerate(weights(f,{key:v[idx] for key,v in raw.items()})):
                    p[r,idx]=np.einsum('ab,bpc->apc',w,y[idx])
                    p[r,idx^2]=p[r,idx]
        pred[mode]=p;logs(mode,j+1,2)
    np.savez(D/'predictions.npz',**pred)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    z=rp.merged();pred=np.load(D/'predictions.npz');out=[];tab=[];rep={}
    for mode in ['native','tail32']:
        a,n,_,c=cp.slices05(center(z[mode]),0);y=pairmean(c-n)
        p=pred[mode]
        need(np.array_equal(p,p[:,np.arange(N)^2]),'pair leakage')
        for j,fr in enumerate(FRAMES):
            key=mode+'_'+fr;r=rep[key]={}
            for i,name in enumerate(MODELS):
                m=r[name]={}
                for k in ['both','single']:
                    def pick(x):return views2(x,j)[k]
                    t=pick(y);b=pick(p[i]);g=m[k]=fit01(q,t,b,pick(p[0]))
                    g['token']=stats99(q,t,b,pick(p[1]))['gain']
                    g['ok']=bool(g['R'][0]>.10 and g['R'][1]>0 and all(g[u][0]>=.05 and g[u][1]>0 for u in ['gain','token']))
                    out.append(dict(target=key,arm=name,level=k,R=g['R'][0],gain=g['gain'][0],token=g['token'][0],ok=g['ok']))
                b=one99((n+p[i]).argmax(-1)!=c.argmax(-1),j)
                m['bad']=b.sum(0).tolist()
                m['old']=one99(n.argmax(-1)!=c.argmax(-1),j).sum(0).tolist()
                t=views2(c-a,j)['single'];u=views2(n-a,j)['single']
                m['correction']=stats99(q,t,u+pick(p[i]),u)
        for i,row in enumerate(testrows(q)):
            tab.append(dict(case=mode+'_'+row['case_id'],**{k:float(np.linalg.norm(y[i]-p[u,i])) for u,k in enumerate(MODELS)}))
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
