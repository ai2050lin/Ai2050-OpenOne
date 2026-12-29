"""Post-hoc localization control. Actual local probe directions are privileged, never an early prediction."""
from p4728_score import *
def directions(path):
    a=np.load(path)
    return frame(a['G'].astype(float),a['d'].astype(float))
def late(tag):
    d=R/tag;p=prev27/tag
    x=directions(p/'source.npz')
    z=np.load(p/'joint.npy')[0].astype(float)
    r=center(((z[1:9:2]-z[2:9:2])/2)[...,words])
    r=r.reshape(4,250,2,2,2,15).transpose(1,0,2,3,4,5)
    r=r/np.load(p/'source.npz')['length'].reshape(250,1,1,1,1,1)
    A=x.reshape(1000,-1)
    # Mean across recipients. One shared readout per question, no new receiver state used.
    y=r.mean((2,3)).reshape(1000,-1)
    W0=A.T@np.linalg.solve(A@A.T+.75*np.eye(1000),y)
    rng=np.random.default_rng(4728)
    ctrl=W0[rng.permutation(len(W0))]
    results={};w=W(128)
    for f,k in enumerate(['reported','typical']):
        v=directions(d/f'source{f}.npz');N=len(v)
        yy=np.load(d/f'target{f}.npz')
        base=yy['H']
        mu=targets(tag)['H'].mean(0)
        def eval0(x):
            r=(x.reshape(-1,W0.shape[0])@W0).reshape(N,4,2,15).transpose(0,2,1,3)
            return np.broadcast_to(shape(r@r.swapaxes(-1,-2))[:,None,None],base.shape)
        data=dict(orient=eval0(v),other=eval0(np.roll(v,4,axis=0)),isotropic=np.broadcast_to(shape(v@v.swapaxes(-1,-2))[:,None,None,None],base.shape))
        W0,ctrl=ctrl,W0;data['shuffled']=eval0(v);W0,ctrl=ctrl,W0
        # Out-of-training fixed axes as a check on extrapolation of the same response map.
        data['mean']=np.broadcast_to(mu,base.shape)
        data['hs14']=np.load(d/'forecast.npz')['h14_H'][512*f:512*(f+1)]
        vals={}
        for key,fn in [('H',lambda u:u),('ref',rotation)]:
            errors={name:mse(fn(group(a-base)))for name,a in data.items()}
            vals[key]={name:ci(1-(w@z)/(w@errors['mean']))for name,z in errors.items()}
        results[k]=vals
        np.save(d/f'privileged{f}.npy',data['orient'][:,0,0])
    write(d/'late.json',summarize(results))
    print(tag,results['reported'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:late(tag)
