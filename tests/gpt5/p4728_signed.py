"""Exploratory indirect learner: learn signed odd responses before squaring. Uses no new deep endpoints."""
from p4728_score import *
def signed(tag):
    d=R/tag
    j=np.array(read(R/f'{tag}.json')['indices']).reshape(-1,2,2,2)
    z=np.load(prev27/tag/'joint.npy')[0].astype(float)
    y=center(((z[1:9:2]-z[2:9:2])/2)[...,words]).reshape(4,250,2,2,2,15).transpose(1,0,2,3,4,5)
    y=y.mean((2,3))/np.load(prev27/tag/'source.npz')['length'].reshape(250,1,1,1)
    Y=y.reshape(250,-1)
    out={}
    for layer in (0,8,14):
        features=[]
        with np.load(d/f'early{layer}.npz')as a:
            for name in ['pool','end']+(['tail']if layer else []):
                x=a[name];vec=np.concatenate([x[4096:].reshape(250,2,2,2,-1)[:,0],x[j[:,0]]]).astype(float)
                if name!='tail':vec=vec[:,:,:1]
                delta=unit((vec[:,0]-vec[:,1]).reshape(len(vec),-1))
                avg=(vec[:,0]+vec[:,1]).reshape(len(vec),-1)
                avg=unit(avg-avg[:250].mean(0))
                features.append((delta@delta[:250].T)*(.8+.2*(avg@avg[:250].T)))
        kernel=np.mean(features,0)
        pred=(kernel[250:]@np.linalg.solve(kernel[:250]+.75*np.eye(250),Y)).reshape(-1,4,2,15).transpose(0,2,1,3)
        out['h'+str(layer)]=pred
    np.savez(d/'signed.npz',**out)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:signed(tag)
