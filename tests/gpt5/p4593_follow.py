from p4593_score import *
def run(stage):
    d,p=start('test1');path=verified(stage)
    q=np.load(path/'cases.npy')
    need(np.array_equal(q,np.load(d/'cases.npy').reshape(30,12,6)[:,:2].reshape(60,6)),'matched')
    r=np.load(path/'causal.npz');y=cent(r['y'].astype(float));x=y[0];dose=r['dose']
    arm=['original','five','random','up','gate']
    base=x[:,0,0].argmax(-1)[:,None,None]
    err=lambda v:linear(v,p['W'])-v[:,3:,3:]
    d0=dc(x)
    band={};tests={};byArm={}
    def share(a,b):return ci((WTS@a)/(WTS@b))
    for k,v in zip(arm,y):
        diff=dc(v)-d0;se=loss(diff);e=loss(err(v))
        gain=lambda x,y:ci(1-(WTS@loss(x))/(WTS@loss(y)))
        delta=(v.argmax(-1)!=base)
        byArm[k]=dict(changed=int(delta.sum()),vsOrig=int((v.argmax(-1)!=x.argmax(-1)).sum()),mass=share(se,loss(d0)),removed=gain(dc(v),d0),
           improvement=gain(err(v),err(x)),interImprove=gain(dc(err(v)),dc(err(x))),mse=float(e.mean()),
           relative=float(e.sum()/loss(v[:,3:,3:]-v[:,:1,:1]).sum()))
        band[k]=[se,e]
    for k,ref in [('five','random'),('up','gate')]:
        for z,lab in enumerate(['impact','error']):
            a,c=band[k][z],band[ref][z]
            contrast=a-c if z==0 else c-a
            denom=loss(d0) if z==0 else band['original'][1]
            tests[k+lab]=dict(ci=share(contrast,denom),p=float((1+np.sum(np.abs(PERM@contrast)>=abs(contrast.sum())-1.e-11))/100001))
    holm(tests)
    replay=float(abs(x-cent(np.load(d/'scores.npz')['y'].astype(float).reshape(30,12,6,6,11)[:,:2].reshape(x.shape))).max())
    result=dict(replay=replay,control=r['ctrl'].tolist(),norm=float(abs(dose[:,:,3:]-1).max()),gap=float(abs(dose[:,:,0]-dose[:,:,1]).max()),amplitude=dose.mean((0,1)).tolist(),arms=byArm,tests=tests)
    save(D/'follow.json',result);print(result)
if __name__=='__main__':run(sys.argv[1])
