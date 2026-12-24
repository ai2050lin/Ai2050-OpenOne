from p4590_compare import *
def lm(z1,z0):
    # logarithmic mean for positive arguments passed in log coordinates
    dz=abs(z1-z0)
    return np.exp(np.maximum(z1,z0))*np.divide(-np.expm1(-dz),dz,out=np.ones_like(dz),where=dz>0)
def projector(r):
    hp,hm=np.moveaxis(r['h'][:,1:].astype(float),1,0)
    w=r['colors'].astype(float)*r['norm'].astype(float)
    rms=lambda h:np.sqrt(np.mean(h*h,1,keepdims=True)+float(r['eps']))
    rp,rm=rms(hp),rms(hm)
    mp=(hp+hm)/2
    y=(hp/rp)@w.T;z=(hm/rm)@w.T
    gg=[]
    for a,b0,m in zip(*[np.split(v,np.cumsum(list(map(len,ix['choices'])))[:-1],axis=axis)for v,axis in [(y,1),(z,1),(w,0)]]):
        f=lambda u:np.logaddexp.reduce(u,axis=1,keepdims=True)
        coef=lm(a,b0)/lm(f(a),f(b0))
        v=coef@m
        gg.append(v*(1/rp+1/rm)/2-mp*(2*(mp*v).mean(1,keepdims=True)/(rp*rm*(rp+rm))))
    return np.stack(gg,1)
def project():
    d=verify90('path1')
    x=np.load(d/'readout.npz');A=projector(x);y=np.load(d/'scores.npz')
    target=(y['plus'].astype(float)-y['minus'])*10
    lens=np.load(d/'lens.npz')
    M=np.zeros((len(target),32,5,11));sumh=np.zeros_like(x['h'][:,0],dtype=float)
    for j in range(32):
        v=np.load(d/f'path{j+8}.npy')
        M[:,j]=v.astype(float)@A.transpose(0,2,1)
        sumh+=v.sum(1,dtype='f8')
    dh=(x['h'][:,1].astype(float)-x['h'][:,2])*10
    delta=target-M.sum((1,2));drift=float(abs(delta).max())
    print('finite',drift,abs(dh-sumh).max(),float(abs((dh[:,None]@A.transpose(0,2,1))[:,0]-target).max()))
    out=dict(drift=drift,measuredHiddenDrift=float(abs(dh-sumh).max()),projection=sha(D/'projection.md'))
    need(drift<.002,'attribution')
    wt=weights9(fam9)
    tgt=cent(target[sl]);den=(tgt**2).reshape(N,-1).mean(1)
    def metric(z):
        v=cent(z[sl]);err=((tgt-v)**2).reshape(N,-1).mean(1)
        dot=(v*tgt).reshape(N,-1).mean(1)
        return dict(gain=ci(1-(wt@err)/(wt@den)),share=ci((wt@dot)/(wt@den)),ratio=float(np.linalg.norm(v)/np.linalg.norm(tgt)),sign=float((v*tgt>0).mean()))
    labels=['source','attention','value','mlp','numeric']
    data=[]
    for k,(start,end)in dict(mid=(8,20),up=(20,26),central=(26,32),late=(32,40),all=(8,40)).items():
        v=M[:,start-8:end-8].sum(1)
        out[k]={lab:metric(v[:,i])for i,lab in enumerate(labels)}
        out[k]['net']=metric(v.sum(1))
        print(k,np.round([s['share'][0]for s in out[k].values()],4))
    g={}
    for l in range(9,41):
        raw=lens['h'+str(l)]
        h=(raw[:,1].astype(float)-raw[:,2])*10
        parts=M[:,l-9]
        # observed lens vs a priori fixed scaling, and a retrospective projection
        s=dict(local=metric(h),half=metric(h/2),double=metric(h*2),retrospective=metric(M[:,:l-8].sum((1,2))))
        g[str(l)]=s
        data.append([l,*[metric(parts[:,j])['share'][0] for j in range(5)],s['local']['share'][0],*s['local']['gain'],s['retrospective']['gain'][0]])
        if l in [20,26,32,36,40]:print(l,np.round(s['local']['gain'],4),np.round(s['retrospective']['gain'],4))
    out['lens']=g
    j=ix9['SAEL6'];q=M[4*j:4*j+4]
    out['SAEL6']={HUES[c]:dict(total=(target[4*j:4*j+4,8]-target[4*j:4*j+4,c]).tolist(),parts=(q[:,:,:,8]-q[:,:,:,c]).sum(1).mean(0).tolist())for c in [1,7]}
    with (D/'path.csv').open('w',newline='')as f:
        w=csv.writer(f);w.writerow(['hs',*labels,'local_projection','local_gain','lo','hi','retrospective_gain']);w.writerows(data)
    np.savez(D/'projection.npz',parts=M,remainder=delta,target=target)
    save(D/'projection.json',out)
if __name__=='__main__':
    with threadpool_limits(limits=4):project()
