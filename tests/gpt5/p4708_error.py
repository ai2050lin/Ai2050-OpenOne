"""Post hoc residual accounting. No change of frozen predictions."""
from p4708_evaluate import *
def decomp(tag):
    f=R/tag[0];z=np.load(f/'pred.npz')
    doc=read(R/f'{tag}.json')
    actual=effects(np.load(f/'dynamic.npz'))
    frames=np.array([r['frame']for i,r in enumerate(doc['binary'])if not i&2])
    ans={}
    for target in ['gainDelta','common','receiver']:
        v=ranges[target]
        s=ans[target]={}
        for code in ['ctx14','mix14','template','mean']:
            err=actual[:,v]-z['256'+code][:,v]
            common=err.mean(0,keepdims=True)
            layout=np.stack([err[frames==k].mean(0)for k in frames])
            den=(err**2).sum()
            shares=np.array([len(err)*(common**2).sum(),((layout-common)**2).sum(),((err-layout)**2).sum()])/den
            assert abs(shares.sum()-1)<1.e-6
            s[code]=dict(total=float(den),globalFraction=float(shares[0]),layoutFraction=float(shares[1]),withinFraction=float(shares[2]))
    t=third(*(np.load(f/'endpoints.npz')[k][256:]for k in ['base','14oF']))
    p=z['288ctx14'];q=third(p[:,:11],p[:,11:22])
    y=np.load(f/'endpoints.npz')
    actualRanks=np.argsort(-y['base'][256:],axis=1)
    guessedRanks=np.argsort(-p[:,:11],axis=1)
    same=(np.sort(actualRanks[:,:2])==np.sort(guessedRanks[:,:2])).all(1)
    ans['third']=dict(nCorrectFirstTwo=int(same.sum()),amongPositive=int((same&t['out']).sum()),
        trueFirstTwoOnly=detect(t,third(p[:,:11],p[:,11:22],actualRanks),np.ones(288,bool)),
        trueEndpointOnly=detect(t,third(p[:,:11],y['14oF'][256:],guessedRanks),np.ones(288,bool)))
    write(R/f'{tag}_error.json',ans)
    print(tag,ans['gainDelta']['ctx14'],int(same.sum()),int((same&t['out']).sum()),[round(ans['third'][k]['F1'],3)for k in ['trueFirstTwoOnly','trueEndpointOnly']])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:decomp(tag)
