"""Auxiliary opposing-action sign test. Frozen before the new outcomes, not a primary test."""
from p4641_score import *
def main():
    check_write(Z,1<<25)
    assert not (Z/'opposite1').exists()
    r,ix,d=truth();u=d[1::2];a=u[:,0];h=u[:,3]-u[:,2];h0=d[::2,3]-d[::2,2]
    j=np.arange(len(a))^1
    nn=np.array([o['n']for o in r[1::2]])
    # Source intervention response from alias D, sign fixed by C response similarity
    # or estimated solely from target and source lengths. Real target D start throughout.
    def signed(v,condition):return np.where(condition[:,None],-v,v)
    p={'reverse':-h[j],'Csign':signed(h[j],(h0*h0[j]).sum(1)<0),'len':signed(h[j],(nn>4)!=(nn[j]>4))}
    source=np.load(Z/'external.npz');pairs=np.array(read(Z/'external.json')['pairs'])
    other=np.arange(len(j));other[pairs]=pairs[:,::-1]+1
    p['wrongReverse']=-h[other]
    # Remove average form-specific response using only training C effects on last and whole
    base,whole=np.load(M/'fit1/y.npy').astype(float);last=np.load(Z/'fit1/y.npy')[1].astype(float)
    delta=whole+base-2*last;delta-=delta.mean(-1,keepdims=True)
    mu=delta.reshape(-1,2,11).mean(0)[np.arange(len(a))%2]
    p.update(formMean=mu,sharedPlus=mu+h[j]-mu[j],sharedMinus=mu-h[j]+mu[j])
    p.update({k:v[:,1]-a for k,v in source.items()if k in ('local','aliasD','sameC','mean','zero')})
    np.savez(Z/'sign.npz',**p)
    write(Z/'sign.json',dict(time=time.strftime('%F %T'),sha=sha(Z/'sign.npz'),code=sha(Path(__file__)),note='exploratory, predictions before opposite1; C signs use measured C'))
if __name__=='__main__':main()
