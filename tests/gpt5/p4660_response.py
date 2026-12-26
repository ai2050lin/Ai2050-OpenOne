"""One response tensor per model. Axes: language, target, reference, intervention, quantity, color."""
from p4660_design import *

def center(v):
    return v-v.mean(axis=-1,keepdims=True)

def energy(v):
    return (v*v).mean(axis=-1)

def units(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)

def measurements(tag,test):
    path=check(folder(tag,3 if test else 1))
    raw=np.load(path/'scores.npz')
    def cell(key):
        y=raw[key+'_natural'].astype(float)
        x=y-raw[key+'_erase']
        j=(raw[key+'_plus'].astype(float)-raw[key+'_minus'])*4
        return center(np.stack([y,x,j],axis=-2)).reshape(2,-1,3,11)
    base=cell('open')
    effects=np.stack([np.stack([cell(f'r{i}_{k}')-base for k in [1,2,3]],axis=2)
                       for i in range(3)],axis=2)
    def probes(prefix):
        return center(np.stack([(raw[f'{prefix}_{i}_1'].astype(float)-raw[f'{prefix}_{i}_-1'])*4
                                for i in range(6)],axis=-2))
    valid=np.load(path/'valid.npy')
    jac=np.zeros((2,len(valid),6,11))
    jac[:,valid]=np.stack([probes('base'),probes('other')])
    return base,effects,jac.reshape(2,2,-1,6,11),valid.reshape(2,-1)

def subspace(Y):
    flat=Y.reshape(-1,11)
    return np.linalg.eigh(flat.T@flat)[1][:,::-1].copy()

def project(Y,U,rank):
    return (Y@U[:,:rank])@U[:,:rank].T
