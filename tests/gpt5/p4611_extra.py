from p4611_score import *
def summarize(x,lab,names):
    m=margin(x,lab[:,None,None])
    e=m[...,1:]-m[...,:1]
    c=np.stack([axes(z) for z in e])
    idx=rng.integers(len(lab),size=(8000,len(lab)))
    out={}
    for k,s in enumerate(names):
        v=c[k];dif=v-c[0]
        out[s]=dict(C=float(v[...,0].mean()),D=float(v[...,1].mean()),Dloss=ci((-dif[idx,...,1]).mean((1,2))),rms=rms(e[k]-e[0]),
            Cerr=rms(dif[...,0]),Derr=rms(dif[...,1]),flips=int((x[k,:,:,0].argmax(-1)!=x[0,:,:,0].argmax(-1)).sum()),
            positive=int((v[...,1]>0).all(1).sum()),taught=int((m[k,:,[0,1],[1,2]]>0).sum()))
    return out,c
labs=np.array([r['new']for r in read(R/'qwen.json')['pairs']])
def twins():
    d=verify('twin1')
    a=read(d/'check.json')
    y=np.load(d/'scores.npy').astype(float)
    ii=a['pairs']
    err=float(abs(y[0]-np.load(B/'q1/all.npz')['scores'][0,ii]).max())
    assert err<.002
    out,v=summarize(y,labs[ii],a['names'])
    write(B/'twins.json',dict(check=err,out=out))
    print(out)
def dose():
    d=verify('dose1')
    x=np.load(d/'read.npz')
    gold=np.repeat([r['gold'] for r in read(U/'joint.json')['joint']],4)
    z=margin(x['scores'].astype(float),gold)
    out={}
    for i,k in enumerate(read(d/'check.json')['labels']):
        def cos(a):
            v=x[a].astype(float)
            return float(v[i]@v[0]/np.linalg.norm(v[i])/np.linalg.norm(v[0]))
        out[k]=dict(norm=float(np.linalg.norm(x['states'][i])),cos=cos('states'),key=cos('key'),value=cos('value'),mass=float(x['weights'][i].mean()),rms=rms(z[i]-z[0]),flips=int((z[i]<0).sum()))
    out['blockedDirError']=rms(z[10]-z[5])
    write(B/'dose.json',out)
    print(out)
def source():
    d=verify('src1');x=np.load(d/'scores.npy').astype(float)
    arms=read(d/'check.json')['arms']
    out={};cd=[]
    for i,k in enumerate(['all','first','rest']):
        out[k],c=summarize(x[:,:,:,[0,1+i*2,2+i*2],:],labs,arms)
        cd.append(c)
    out['interaction']={k:np.sqrt(((cd[0][i]-cd[1][i]-cd[2][i])**2).mean((0,1))).tolist()for i,k in enumerate(arms)}
    out['saveRatio']=(out['rest']['ko']['rms']-out['rest']['lateKV']['rms'])/(out['all']['ko']['rms']-out['all']['lateKV']['rms'])
    write(B/'source.json',out)
    print(out['saveRatio'])
if __name__=='__main__':
    check_write(B,2**24)
    dict(twins=twins,dose=dose,source=source)[sys.argv[1]]()
