"""Use only h0, h8 pooled name and original h8 last; recompute test kernel on four name states."""
from p4747_panel import *
def unit(x):
    y=x.reshape(-1,4,2,x.shape[-1]);y=(y-y.mean(1,keepdims=True)).reshape(x.shape)
    return y/np.maximum(np.linalg.norm(y,axis=-1,keepdims=True),1e-12)
def predict(tag):
    d=R/tag;d.mkdir(exist_ok=True);assert not(d/'prediction.json').exists()
    src1=np.load(old45/tag/'early.npz');src2=np.load(prev/tag/'early.npz')
    track=np.load(old45/tag/'track.npz')['late'];o=491*8
    y=np.stack([track[j-13,:o]-track[j-14,:o]for j in windows[tag][0]])
    a=y.reshape(len(y),-1,4,2,y.shape[-1]);y=(a-a.mean(2,keepdims=True)).reshape(y.shape)
    del a,track
    x,z,t=np.load(prev/tag/'history.npz')['trace'][-1,:,:N].copy()
    a,b=src1['h8'],src2['h8']
    assert np.max(abs(b[0,:N]-x))<.0001
    K=0;C=0
    for train,test in [(src1['h0'][0,:o],src2['h0'][0,:N]),(a[2,:o],b[2,:N])]:
        v=unit(train);K+=v@v.T;C+=unit(test)@v.T
    v=unit(a[0,:o]);K=(K+v@v.T)/3
    cross=np.stack([(C+unit(r)@v.T)/3 for r in (x,z,z+t,x-t)])
    masks=src2['masks'];folds=src2['folds'][:,:N]
    out=np.zeros((4,len(y),N,y.shape[-1]),np.float32)
    for f,(mask,test) in enumerate(zip(masks,folds)):
        Q=cross[:,test][:,:,mask].reshape(-1,mask.sum())
        sub=K[mask][:,mask].astype(float);sub.flat[::len(sub)+1]+=.6
        weights=np.linalg.solve(sub,Q.T.astype(float)).T.astype('float32')
        for j in range(len(y)):
            out[:,j][:,test]=(weights@y[j,mask]).reshape(4,-1,y.shape[-1])
        print(tag,'fold',f+1,'/4',time.strftime('%T'),flush=True)
    diff=float(np.max(abs(out[0]-src2['p8'][:,:N])))
    assert diff<.001,diff
    np.save(d/'pred.npy',out)
    write(d/'prediction.json',dict(replay=diff,sha=sha(d/'pred.npy'),when=time.strftime('%F %T'),arms=['X','Z','Z+T','X-T']))
if __name__=='__main__':
    for k in sys.argv[1:]or MODELS:predict(k)
