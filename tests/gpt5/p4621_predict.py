from p4621_solve import *
def indices(ids):
    return ids//12*28+(ids%12//4+2)*4+ids%4
def main():
    check_write(C,1<<24);assert not (C/'lock.json').exists()
    a=np.load(C/'edits.npz')
    dx=a['derivative'][[0,2]]
    base=np.load(B/'solver.npz')['base'].flatten()
    sel=indices(a['queries'])
    panel=read(C/'panel.json');lex=features()
    kernels=[np.zeros((404,404)),lex[2],lex[3],statekernel(8),statekernel(19)]
    labels=np.load(B/'capture1/labels.npy').reshape(-1,2)
    assert (base[sel]>=0).all()
    pred=np.zeros((6,2,51,2,24));alt=np.zeros((2,51,2,24))
    for z,i in enumerate(test):
        for k in range(3):
            mask=a['queries'][z]%12//4==k
            ix=sel[z,mask];te=(ix//28+50)*4+ix%4
            pool=np.array(panel[z]['pool'])
            tr=(pool[:,None]*4+np.arange(4)).flatten()
            train=(tr//4-50)*28+(2+k)*4+tr%4
            assert not set(families[te//4])&set(families[tr//4])
            target=dx[:,z].reshape(4,-1)[:,train].T
            for j,K in enumerate(kernels):
                def mat(t):
                    return K[t][:,tr]+.25*np.equal.outer(t%4//2,tr%4//2)+.25*np.equal.outer(g[t//4],g[tr//4])
                v=mat(te)@np.linalg.solve(mat(tr)+.1*np.eye(len(tr)),target-target.mean(0))
                pred[j,:,z][:,:,mask]=(target.mean(0)+v).T.reshape(2,2,-1)
            pred[-1,:,z][:,:,mask]=dx[:,z][:,:,ix]
            if not k:alt[:,z][:,:,mask]=-dx[:,z][:,:,ix-8]
    assert np.isfinite(pred).all()
    for z in range(51):
        assert np.allclose(dx[:,z][:,:,sel[z]],pred[-1,:,z])
    np.savez(C/'pred.npz',pred=pred,base=base[sel],labels=labels[sel],alt=alt,ix=sel)
    files=[C/'seal.json',C/'edits.npz',C/'pred.npz',C/'constraints.json',C/'freeze.md',C/'kernel1/done.json',*C.parent.parent.glob('p4621_*.py')]
    write(C/'lock.json',dict(time=time.strftime('%F %T'),files={str(f.relative_to(ROOT)):sha(f)for f in files}))
    print('loss risks by candidate',((pred+base[sel][None,None,:,None])<0).sum((2,3,4)))
if __name__=='__main__':main()
