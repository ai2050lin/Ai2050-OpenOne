"""Supplement, not a pre-forward forecast: hold out one half of the genera in each direction."""
from p4728_score import *
def cross(tag):
    d=R/tag
    rows=read(R/f'{tag}.json')['rows']
    length=np.array([r['end']-r['lo']for r in rows]).reshape(2,512,2,2)[:,:,:,0,None]
    # [template,plant,form,query,axis,word]
    m=np.load(d/'common.npy').astype(float)
    m=center(((m[1::2]-m[2::2])*.5)[...,words]).reshape(8,2,512,2,2,15).transpose(1,2,3,4,0,5)
    def gram(z):return shape(z@z.swapaxes(-1,-2))
    own=np.stack([np.load(d/f'target{f}.npz')['H'] for f in [0,1]])
    # [template,128,4 pairs,form,side,q,4,4] -> [template,512 plants,form,q,4,4]
    own=own.reshape(2,128,4,2,2,2,4,4)[:,:,:2].transpose(0,1,2,4,3,5,6,7).reshape(2,512,2,2,4,4)
    y=np.stack([gram(m[...,:4,:]),gram(m[...,4:,:]),own],axis=3)
    outputs={}
    for task,trfmt,teform in [('same',0,0),('transfer',1,1)]:
        Y=y[trfmt,:,0];Z=y[0,:,teform]
        records={}
        sets=[(np.arange(256),np.arange(256,512)),(np.arange(256,512),np.arange(256))]
        predictions={k:np.zeros_like(Z)for k in ['constant','length','h0','h8','h14']}
        for i,j in sets:
            predictions['constant'][j]=Y[i].mean(0)
            a=np.concatenate([length[trfmt,i,0],length[0,j,teform]],0)
            K=np.exp(-((a-a[:256].T)**2)/max(1.,4*a[:256].var()))
            def estimate(label,kernel):
                u=Y[i].reshape(256,-1);mu=u.mean(0)
                pred=mu+kernel[256:]@np.linalg.solve(kernel[:256]+.75*np.eye(256),u-mu)
                predictions[label][j]=psd(pred.reshape(Z[j].shape))
            estimate('length',K)
            for k in [0,8,14]:
                mats=[]
                with np.load(d/f'early{k}.npz')as a:
                    for field in ['pool','end']+(['tail']if k else []):
                        data=a[field][:4096].reshape(2,512,2,2,-1)
                        for q in ([0,1]if field=='tail'else [0]):
                            x=np.concatenate([data[trfmt,i,0,q],data[0,j,teform,q]]).astype(float)
                            x=unit(x-x[:256].mean(0))
                            mats.append(x@x[:256].T)
                K=np.mean(mats,axis=0);estimate('h'+str(k),.75*K+.25*K*K)
        def half(x):return (x[::2]-x[1::2])/2
        def rms(x):return np.sqrt((x*x).sum((-2,-1)).mean((0,2)))
        for k,p in predictions.items():
            records[k]=dict(rms=rms(p-Z),side=rms(half(p-Z)))
        records['gain14']=dict(overMean=1-(records['h14']['rms']/records['constant']['rms'])**2,overZero=1-(records['h14']['side']/records['constant']['side'])**2)
        outputs[task]=records
        np.savez(d/f'cross_{task}.npz',truth=Z,**predictions)
        print(tag,task,records['gain14'])
    write(d/'cross.json',summarize(outputs))
if __name__=='__main__':
    for t in sys.argv[1:]or MODELS:cross(t)
