"""Unregistered error attribution for the frozen predictor; no refitting of hyperparameters."""
from p4616_analysis import *
def main():
    check_write(Z,1<<24)
    z=np.load(Z/'terms.npz')
    f=np.load(Z/'pred.npz')
    inp=f['features'].astype(float)
    x=inp/np.linalg.norm(inp,axis=2,keepdims=True)
    tokens=[orig['rows'][16*i+j]['ids'][orig['rows'][16*i+j]['start']:orig['rows'][16*i+j]['end']] for i in range(101)for j in (0,3,6,9)]
    vocab={t:i for i,t in enumerate(sorted(set(sum(tokens,[]))))}
    c=np.stack([np.bincount([vocab[t]for t in a],minlength=len(vocab))for a in tokens]).astype(float)
    c/=np.linalg.norm(c,axis=1,keepdims=True)
    l=np.asarray(list(map(len,tokens)))
    sim=(np.exp(-np.square(np.subtract.outer(l,l))/4)+c@c.T+np.einsum('ihk,jhk->ij',x,x)/3)/3
    def pair(form,sign):
        a=np.kron(np.eye(101),np.array([1,sign])/np.sqrt(2))
        return a@sim[form::2,form::2]@a.T
    # The original fit is linear in its labels so split it without changing the deployed predictions.
    label=np.stack([z['oldScale'],z['oldAngle']],-1)
    pred=np.zeros_like(label)
    assert np.array_equal(f['fold'],families%4)
    for j in (0,1):
        h=(1+pair(0,1))*pair(j,-1)/3
        for b in range(4):
            ix=f['fold']==b;train=~ix
            assert set(families[ix]).isdisjoint(families[train])
            pred[ix,:,j]=(h[ix][:,train]@np.linalg.solve(h[train][:,train]+.1*np.eye(sum(train)),label[train,:,j].reshape(sum(train),4))).reshape(-1,2,2)
    err=abs(pred.sum(-1)-f['prediction'][-1]).max()
    assert err<1e-7
    y=np.stack([z['scale'],z['angle']],-1)
    residual=pred-y
    def mean(x):return np.asarray(summary(x[test].mean(1),test))
    var=mean(residual**2)
    cross=ci(2*(residual[test,...,0]*residual[test,...,1]).mean(1),test)
    assert np.allclose(var.sum(-1)+np.array(cross)[:,0],np.square(read(Z/'forecast.json')['metrics']['hold']['rms'][-1]))
    doc=dict(maxErr=float(err),rmseByTerm=np.sqrt(var).tolist(),predRMS=np.sqrt(mean(pred**2)).tolist(),errorCross=cross,
        withTrueScale=ci((residual[test].sum(-1)**2-residual[test,...,1]**2).mean(1),test),
        withTrueAngle=ci((residual[test].sum(-1)**2-residual[test,...,0]**2).mean(1),test))
    np.save(Z/'termPrediction.npy',pred);write(Z/'factor.json',doc);print(doc)
if __name__=='__main__':main()
