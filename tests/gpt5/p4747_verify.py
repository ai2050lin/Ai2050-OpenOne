"""Readback of raw outputs, intervention energy, blocked witness and held-out kernel solve."""
from p4747_score import *
def verify(tag):
    d=R/tag;doc=read(R/f'{tag}.json');win,near=windows[tag]
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
    assert sha(d/'pred.npy')==read(d/'prediction.json')['sha']
    assert sha(d/'match.npz')==read(d/'match.json')['sha']
    err=read(d/'audit.json')
    def compare(k,a,b,limit=.001):
        u=float(np.abs(a-b).max())
        assert u<limit,(k,u)
        err[k]=max(err.get(k,0),u)
    c=np.load(d/'chain.npz');cost=np.load(d/'computed.npz')['errors']
    for nm,g in [('chain',read(prev/f'{tag}.json')),('natural',doc),('identity',doc)]:
        a=np.load(d/(nm+'.npz'));l=a['logits'];t=a['tokens'];v=a['values']
        assert np.isfinite(l).all()and np.isfinite(a['kl']).all()
        for i,(col,)in enumerate(g['cols']):
            s=t==col
            if s.any():compare('vocab',v[s],np.broadcast_to(l[:,:,i,None],v.shape)[s])
    x=c['logits'].astype('float64')[:,:,:11]
    i,j=np.triu_indices(11,1);gg=x[:,:,i]-x[:,:,j]
    cc=((gg-gg[0])**2).mean(2)
    compare('cost',cc,cost)
    vv=read(R/f'{tag}_chain.json')['tests']
    mu=cc.mean(1)
    ge=(mu[8]+mu[9]-mu[12]-mu[13])/2
    compare('contrasts',np.array([v[0]for v in vv.values()]),np.array([mu[4]-mu[3],mu[1]-mu[3],mu[5]-mu[6],mu[4]-mu[6],mu[20]-mu[19],mu[20]-mu[22],mu[16]-mu[19],ge,ge-(mu[10]+mu[11]-mu[14]-mu[15])/2]))
    old=np.load(prev/tag/'scores.npz')['logits']
    sub=np.load(prev/tag/'metrics.npz')['sub'];q=sub<N
    compare('freeZprior',x[16,sub[q]],old[0,q,:11],.01)
    L=np.load(d/'energy.npz');energy=L['lengths']
    lookup=dict(zip(L['actual'],energy))
    for j,k in zip(win,near):
        compare('equalDose',lookup[j][0],lookup[k][0])
        compare('smallerDose',lookup[j][0],np.minimum(lookup[j][-1],lookup[k][-1]),.01)
        compare('matchedEnergy',(lookup[j][1:5]/lookup[k][1:5])**2,1,.003)
    a=L['changes'];b=L['delta']
    r=a.reshape(len(a),-1,4,2,a.shape[-1])
    compare('group',b,(r-r.mean(2,keepdims=True)).reshape(a.shape))
    pairs=np.load(d/'match.npz')['pairs'];valid=(pairs[:,:2]>=0).all(1).repeat(2)
    l=np.load(d/'identity_writes.npz')['lengths'][:,:,[*np.where(valid)[0]]]
    compare('idEqual',l[:,1:3]/np.maximum(l[:,:1],1e-12),1,.001)
    nat=np.load(d/'natural.npz')['logits'][0];m=len(pairs)*2
    q=np.load(d/'qualified.npz');labels=np.array([r['gold']for r in doc['rows']])
    nom=np.array([np.argmax(y[:11]) if z<11 else 11+np.argmax(y[11:]) for y,z in zip(nat,labels)])
    assert np.array_equal(nom,q['natural'])
    witness=(nom==labels).reshape(2,2,-1,2).all((0,1,3))
    assert np.array_equal(witness,q['both'])
    assert np.array_equal(witness&witness[pairs[:,0]]&witness[pairs[:,1]]&valid[::2],q['strict'])
    compare('idNative',nat[-m:],np.load(d/'identity.npz')['logits'][0],.01)
    del a,b,r
    # Recover prediction deltas by solving on name differences only. All fixed features cancel in the test kernel.
    src=np.load(old45/tag/'early.npz');mask=np.load(prev/tag/'early.npz')['masks']
    track=np.load(old45/tag/'track.npz')['late'];n=491*8
    y=np.stack([track[j-13,:n]-track[j-14,:n]for j in win]).astype(float)
    del track
    H=y.reshape(len(y),-1,4,2,y.shape[-1]);H-=H.mean(2,keepdims=True)
    def unit(z):
        a=z.astype('float64').reshape(-1,4,2,z.shape[-1]);a-=a.mean(1,keepdims=True)
        b=a.reshape(z.shape)
        return b/np.maximum(1e-12,np.linalg.norm(b,axis=1,keepdims=True))
    X,Z,T=np.load(prev/tag/'history.npz')['trace'][-1,:,:N].copy()
    rows=np.array([0,9,18,27])
    xx=np.stack([unit(q)[rows]for q in (X,Z,Z+T,X-T)])
    x8=src['h8'];B=unit(x8[0,:n])
    G=B@B.T
    for arr in [src['h0'][0,:n],x8[2,:n]]:
        u=unit(arr);G+=u@u.T
    G/=3
    p=np.load(d/'pred.npy',mmap_mode='r')
    for i,j in enumerate(rows):
        z=mask[i];K=G[z][:,z]
        K.flat[::len(K)+1]+=.6
        cross=(xx[1:,i]-xx[:1,i])@B[z].T/3
        coeff=np.linalg.solve(K,cross.T)
        answer=coeff.T@y[:,z]
        compare('predictionDifference',answer,(p[1:,:,j]-p[0:1,:,j]).transpose(1,0,2))
    write(R/f'{tag}_verify.json',err);print(tag,err,flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:verify(tag)
