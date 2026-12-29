"""P4739 preregistered estimates, error decompositions, and item audit."""
from p4739_panel import *
from tools.power_analysis import check_phase
import json
def ss(x):return (x*x).sum(-1)
def gain(x,y):
    den=(x*x).sum()
    return float(1-((x-y)**2).sum()/den) if den>0 else None
def phy(x):return float(np.sqrt((x*x).mean()))
def interval(d):
    v=d[:768].reshape(384,2).mean(1)
    rng=np.random.default_rng(4739)
    boot=v[rng.integers(384,size=(10000,384))].mean(1)
    return [float(v.mean()),*np.quantile(boot,[.025/12,1-.025/12]).tolist()]
def slope(m,h):return center((m[...,1,:,:]-m[...,2,:,:])/(2*h))
def measure(tag,fp=None):
    d=R/tag;doc=read(R/f'{tag}.json');rows=doc['rows']
    for k,v in read(R/'seal.json').items():assert sha(ROOT/k)==v,k
    for k,v in read(d/'done.json').items():assert sha(d/k)==v,k
    for k in ['early','train']:assert read(d/(k+'.json'))['sha']==sha(d/(k+'.npz'))
    times=[(d/n).stat().st_mtime_ns for n in ['train.json','early.json','map.npz','slope.npz','scores.npz']]
    assert times==sorted(set(times))
    def load(n):return np.load(d/(n+'.npz'))
    m=load('map');f=load('early');T=load('train')['Y'];s=load('scores');w=load('slope')
    j=int(m['j']);h=float(w['half']);labels=read(d/'arms.json')
    gu=m['gu'].astype(float);z=m['z'][:,:,j].astype(float);pos=m['pos'];idx=m['idx']
    l=s['logits'].astype(float);kl=s['kl'];tokens=s['tokens'][:,:,0];token=dict(zip(labels,tokens));n=len(rows)
    assert n==1024 and l.shape==(len(labels),n,11) and np.isfinite(l).all() and np.isfinite(kl).all()
    assert np.array_equal(pos,[len(r['ids'])-1 for r in rows])
    L=dict(zip(labels,center(l)));win={k:a.argmax(-1)for k,a in L.items()};E={k:ss(a-L['J']) for k,a in L.items()}
    check=read(d/'audit.json')
    M=w['modes'].astype(float);stack=w['levels'].astype(float);S=slope(M,h);v=slope(stack,h)
    check['suffix']=float(abs(center(M[:,0])-L['D']).max())
    check['slope']=float(abs(S[0]-(L['plus']-L['minus'])/(2*h)).max())
    check['z']=float(abs(z-gu.prod(-1)).max())
    check['direct']=float(abs(v[-1]-S[0]).max())
    trace=m['trace'].astype(float)
    gold=np.array([r['gold']for r in rows]);ok=(win['nat']==gold)&(np.sort(l[0])[:,-1]>np.sort(l[0])[:,-2])
    full=tokens[0]==np.array([doc['cols'][h][0]for h in gold])
    verified=ok.reshape(-1,2).all(-1).repeat(2)
    margin=np.diff(np.sort(L['J'])[:,-2:],axis=-1).ravel()
    delta=gu[2]-gu[1];dz=z[2]-z[1];mu=T.mean(0);a=gu[3]-gu[1];b=gu[4]-gu[1]
    y=np.c_[delta,dz,S[0],L['D'],L['J']-L['D'],gu[2]+gu[1]-gu[5]-gu[6]]
    p={k:f['p'+k]for k in ['0','8','14']}
    train=np.load(old38/tag/'early.npz')
    for k,u in p.items():
        q=krr(train['hs'+k].astype(float),T,f['hs'+k][:,::59].astype(float))
        check['forecast'+k]=float(abs(q-u[::59]).max())
    assert max(check.values())<.01,check
    main=(y-mu)**2-(y-p['14'])**2
    tests=[interval(x) for x in (main[:,0],main[:,1],main[:,3:14].sum(1),E['D']-E['z14'])]
    ans=dict(model=tag,unit=int(idx[j]),power=check_phase(.05,384,.1),checks=check,primary=tests,passed=[i[1]>0 for i in tests],h=h,cap=float(f['cap']),sets={})
    obj=np.arange(n)<768;low=(margin>0)&(margin<=.5);tight=low&(margin<=.1)
    error=win['D']!=win['J']
    pred={}
    for k,q in p.items():
        pred[k]=dict(sealed=q[:,14:25]+q[:,3:14]*f['dose'+k][:,None],base=q[:,14:25],
             atD=L['D']+q[:,3:14]*f['dose'+k][:,None],atMean=L['D']+mu[3:14]*f['dose'+k][:,None],
             realS=L['D']+S[0]*f['dose'+k][:,None],trueZ=L['D']+q[:,3:14]*dz[:,None],full=L['D']+S[0]*dz[:,None])
    def tally(y0,y1,i):
        miss=(y1!=win['J']);forecast=y0!=y1
        return dict(saved=int((error&~miss&i).sum()),hurt=int((~error&miss&i).sum()),
                acc=int(sum(~miss&i)),flips=int(sum(forecast&i)),hit=int(sum(forecast&error&~miss&i)))
    perm=load('control')['perm']
    for key,i in {'object':obj,'low':obj&low,'tight':obj&tight,'higher':obj&~low,'both':obj&verified,'qualifiedLow':obj&verified&low,
              'frame0':obj&(np.arange(n)%2==0),'frame1':obj&(np.arange(n)%2==1),'flower':~obj,'flowerLow':~obj&low}.items():
        if not i.any():continue
        info=dict(n=int(i.sum()),entities=int(i.reshape(-1,2).any(1).sum()),ok=int(sum(ok&i)),first=int(sum(i&full)),
                changed=int(sum(i&error)),clampToken=int(sum(i&(token['D']!=token['J']))),identicalControl=int(sum((perm==np.arange(n))&i)),
                branch={},early={},arms={},sensitivity={})
        for r,flag in enumerate(['gate','up']):
            truth=delta[i,r];den=truth@truth;aa=a[i,r];bb=b[i,r]
            info['branch'][flag]=dict(rms=phy(truth),attention=gain(truth,aa),mlp=gain(truth,bb),sum=gain(truth,aa+bb),
                proj=[float(u@truth/den)for u in [aa,bb,truth-aa-bb]],opposite=int(sum(aa*bb<0)),
                rawRMS=np.sqrt((trace[:,:,i,j+3*r]**2).mean(-1)).tolist())
        for k,q in p.items():
            info['early'][k]=dict(skill=[gain(y[i,s]-mu[s],q[i,s]-mu[s])for s in [0,1,2,slice(3,14),slice(14,25),slice(25,36)]],
                sign=(q[i,:3]*y[i,:3]>0).mean(0).tolist(),zero=gain(dz[i],q[i,2]),boundary={})
            for name,B in pred[k].items():
                W=B.argmax(1);init=pred[k]['base'].argmax(1)if name in ('sealed','base')else win['D']
                info['early'][k]['boundary'][name]=dict(tally(init,W,i),strict=int(sum(i&error&(init==win['D'])&(W==win['J']))),
                    false=int(sum(i&~error&(init!=W))),err=phy((B-L['J'])[i]))
        for k in labels:
            info['arms'][k]=dict(tally(win['D'],win[k],i),E=float(E[k][i].mean()),recovery=float(1-E[k][i].sum()/E['D'][i].sum()),
                        tokenMiss=int(sum(i&(token[k]!=token['J']))),KLnat=float(kl[labels.index(k),i].mean()))
        for k,x in zip(['free','freezeAtt','freezeMLP','direct']+[f'B{len(m["chosen"])+u//2}_'+['att','mlp'][u%2] for u in range(10)],S):
            ref=S[0,i];z0=x[i];den=(ref*ref).sum()
            info['sensitivity'][k]=dict(rms=phy(z0),aligned=float((ref*z0).sum()/den),skill=gain(ref,z0),shift=phy(ref-z0))
        info['levels']=[dict(rms=phy(x[i]),skill=gain(S[0,i],x[i]))for x in v]
        info['doseSkill']=[gain(S[0,i],((L['dose'+str(c)]-L['dose'+str(-c)])/(2*c*h))[i])for c in [.5,2.]]
        info['linearSkill']=gain((L['J']-L['D'])[i],(dz[:,None]*S[0])[i])
        ans['sets'][key]=info
    write(R/f'{tag}_results.json',ans)
    if fp:
        for r,row in enumerate(rows):
            fp.write(json.dumps(dict(model=tag,i=r,**row,margin=margin[r],gateUp=gu[:,r].tolist(),change=y[r].tolist(),p14=p['14'][r].tolist(),
                arms={k:[int(token[k][r]),int(win[k][r]),float(E[k][r]),float(kl[a0,r])]for a0,k in enumerate(labels)}),ensure_ascii=False)+'\n')
    print(tag,ans['passed'],len(labels),max(check.values()))
if __name__=='__main__':
    if len(sys.argv)>1:measure(sys.argv[1])
    else:
        with (R/'case_results.jsonl').open('w',encoding='utf8')as fp:
            for tag in MODELS:measure(tag,fp)
