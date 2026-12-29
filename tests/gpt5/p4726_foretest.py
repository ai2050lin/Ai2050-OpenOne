from p4726_score import *
def stats(z,f):
    change=z[1:].argmax(-1)!=z[0].argmax(-1)
    pred=f[1:].argmax(-1)!=f[0].argmax(-1)
    correct=f[1:].argmax(-1)==z[1:].argmax(-1)
    low=np.diff(np.sort(z[0],axis=-1)[...,-2:],axis=-1)[...,0]<=.5
    return dict(total=change.size,actual=change.sum(),tp=(pred&change).sum(),fp=(pred&~change).sum(),fn=(~pred&change).sum(),new=(pred&change&correct).sum(),low=(change&low).sum())
def assess(tag):
    d=R/tag
    y=reshape(np.load(d/'stages.npy')[-1,0].astype(float))
    prior=np.load(prev/tag/'scores.npy')[:,:240].astype(float)
    pred=dict(np.load(d/'forecast.npz'))
    p={k:v.reshape(10,len(pairs),2,2,2,2,17) for k,v in pred.items()}
    outputs={}
    for name,sel in groups.items():
        w=weights(len(sel));r={}
        for a,form in enumerate(['latin','alias']):
            # natural color, both frames
            z=y[13,sel,a,:,:,0,:11]
            true=margins(z)
            loss={};tab={}
            # matched season donor, source on side 1 is signed in reverse
            actual=y[[13,1,2,3,4]][:,sel][:,:,a,:,0,1,:]
            actual[1:,: ,1]=actual[[2,1,4,3],:,1]
            def gain(x):
                v=center(np.take(x[1::2]-x[2::2],words,axis=-1))
                t=(v*v).sum((2,3))
                return t[1]>t[0]
            gt=gain(actual)
            old=gain(prior[[0,6,7,8,9]][:,::2,:,0,1,:])
            majority=old.mean()>.5
            for k,x in list(p.items())+[('shift',np.roll(p['h14'][:,sel],1,axis=1))]:
                if k!='shift':x=x[:,sel]
                est=x[0,:,a,:,:,0,:11]
                e=margins(est)-true
                loss[k]=np.stack([np.mean(e.mean(1)**2,(1,2)),np.mean((e-e.mean(1,keepdims=True))**2,(1,2,3))],1)
                b=dict(rmse=loss[k].mean(0)**.5,win=(est.argmax(-1)==z.argmax(-1)).mean())
                if not a:
                    f=x[[0,6,7,8,9]][:,:,a,:,0,1,:]
                    b.update(positive=gt.sum(),hit=(gt==gain(f)).sum(),baseline=(gt==majority).sum(),majority=bool(majority),trainingPositive=old.sum())
                    for m,cols in [('bloom',list(range(13,17))),('pooled',words)]:
                        b[m]=stats(np.take(actual,cols,axis=-1),np.take(f,cols,axis=-1))
                tab[k]=b
            for k in ('fixed','lex','shift'):
                diff=loss[k]-loss['h14']
                tab[k]['improvement']=bounds(diff.mean(0),w@diff/len(sel),18)
            r[form]=tab
        outputs[name]=r
    write(d/'pred.json',serialize(outputs))
    print(tag,'primary',outputs['within']['latin']['h14'])
if __name__=='__main__':
    for t in sys.argv[1:]or MODELS:assess(t)
