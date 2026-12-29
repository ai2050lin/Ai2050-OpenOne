from p4727_panel import *
names=['S','C','SO','COt','S45','C45','mix00_01','mix10_11','rand1','rand2']
def frame(G,d):
    unit=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
    E=unit(d);F=unit(G-(G*E).sum(-1,keepdims=True)*E)
    return np.stack([E[:,1],F[:,1],E[:,0],F[:,0]],1)
def geometry(A):
    # A has four unit rows. Every row of coeff maps those rows to a single physical direction.
    M=A@A.transpose(0,2,1)
    u,c,v=np.linalg.svd(M[:,:2,2:])
    O=u@v;I=np.broadcast_to(np.eye(4),M.shape)
    s,b=I[:,:2],I[:,2:]
    rot=np.array([[1,1],[-1,1]])/np.sqrt(2)
    cross=np.stack([I[:,i]+I[:,j]for i in (0,1)for j in (2,3)],1)
    coef=np.concatenate([I,O.transpose(0,2,1)@s,O@b,rot@s,rot@b,cross],1)
    coef/=np.sqrt(((coef@M)*coef).sum(-1,keepdims=True))
    return dict(gram=M,singular=c,orientation=O,coef=coef,angles=np.rad2deg(np.arccos(c.clip(-1,1))))
if __name__=='__main__':
    check_write(R,12<<30);assert not (R/'seal.json').exists()
    for tag in MODELS:
        raw=np.load(old/tag/'source.npz')
        A=frame(raw['G'][:122].astype(float),raw['d'][:122].astype(float))
        geo=geometry(A)
        x=np.load(old/tag/'stages.npy')[-1,0,1:9].astype(float).reshape(8,192,2,2,2,2,17)[:,:122,:,:,0]
        v=((x[::2]-x[1::2])/2).swapaxes(0,1).reshape(122,4,-1)
        y=v.reshape(122,4,8,17)[...,[*range(11),13,14,15,16]]
        diag=((y-y.mean(-1,keepdims=True))**2).sum(-1)
        np.savez(R/f'{tag}_prior.npz',**geo,pred=geo['coef']@v,diagonal=geo['coef']**2@diag)
    files=read(R/'verified.json')
    assert files=={**read(P/'p4697/snapshots.json'),**read(old/'final.json')}
    here=R.parent.parent
    src=[R/'protocol.md',*R.glob('*.json'),*R.glob('*prior.npz'),*here.glob('p4727*.py'),here/'p4726_retry.py']
    src.extend(ROOT/f for f in read(old/'seal.json')if f.endswith('.py'))
    write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f) for f in src})
    print('sealed',len(src))
