"""Exploratory late-stage transfer, after inspecting Qwen and GLM. P4743 only for fit."""
from p4744_score import *
def run():
    profiles={'average':[[0,2,3,4]],'independent':[[3,4]],'related':[[0,2]],'split':[[0],[2],[3,4]]}
    for k in MODELS:
        d=R/k;m=np.load(d/'matrix.npz');base=m['base'];y=m['truth'][:,:,0];e=np.load(d/'early.npz')
        old=targets(loadmat(old43/k))[:,:,0];out={};pred={}
        for name,groups in profiles.items():
            def features(x):return np.stack([x[:,ids].mean(1)for ids in groups],1)
            a=features(old);q=features(y);z=np.zeros(len(y));coefs=[]
            for f,use in enumerate(e['mask']):
                test=np.arange(len(y))//8%4==f
                mu=a[use].mean(0);c=np.linalg.lstsq(a[use]-mu,old[use,1]-old[use,1].mean(),rcond=None)[0]
                coefs.append(c.tolist());z[test]=base[test]+(q[test]-mu)@c
            pred[name]=z;out[name]=dict(slopes=coefs)
        pred['raw']=m['shared'];out['raw']={}
        B=(base-y[:,1])**2
        diff=np.stack([B-(z-y[:,1])**2 for z in pred.values()],1)
        interval=resample(diff)
        for j,name in enumerate(pred):
            out[name]['skill']={key:diff[u,j].mean()/B[u].mean()for key in ['all','daily','plant','fresh','clean','known','hard']if (u:=m['mask_'+key]).any()}
            out[name]['interval']=(interval[:,j]/B.mean()).tolist()
        np.savez(d/'transfer.npz',**pred)
        write(R/f'{k}_transfer.json',out)
if __name__=='__main__':run()
