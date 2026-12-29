"""Additional diagnostics after the initial Qwen result; no selection of new units or thresholds."""
from p4754_score import *
def detail(k):
    d=R/k
    pred=np.load(d/'pred.npy')[:,:512].astype(float).reshape(5,32,4,4,-1)
    actual=np.load(d/'dose.npz')['own'][:512].astype(float).reshape(32,4,4,-1)
    err=pred-actual[None]
    mu=err.mean(2,keepdims=True)
    def amount(x):return (x*x).mean((2,3,4))
    total=amount(err);shared=amount(mu);specific=amount(err-mu)
    np.testing.assert_allclose(shared+specific,total)
    def form(v):return dict(reduction=(1-v.sum(1)/v[0].sum()).tolist(),advantage=ci(v[0]-v[3]))
    wrong=np.mean([amount(np.roll(pred,s,axis=2)-actual[None]) for s in [1,2,3]],axis=0)
    # Actual wrong-prediction KL arms differ by one object, restrict to those with equal class.
    kl=np.load(d/'output.npz')['kl'].astype(float)
    same=kl[:,:512].reshape(len(ARMS),32,4,4)[:,:,1:,:].mean((2,3))
    probe=np.load(prev/k/'output.npz')['kl'].astype(float)
    old=kl[[6,15],512:C];paired=probe[[7,12],2:512:4]
    # For bridge, old separate S/U addition vs joint matrix multiply may differ by floating point error.
    report=dict(shared=form(shared),specific=form(specific),overall=form(total),
       itemSameClassKL=ci(same[11]-same[10]),withinClassSSE=ci(wrong[3]-total[3]),share=float(shared[0].sum()/total[0].sum()),
       bridgeMeanAbs=float(abs(old-paired).mean()),bridgeMaxAbs=float(abs(old-paired).max()))
    print(k,'class vs item',report['share'],report['shared']['reduction'][3],report['specific']['reduction'][3],report['itemSameClassKL'],report['bridgeMaxAbs'])
    return report
if __name__=='__main__':
    v={k:detail(k)for k in MODELS}
    a=[dict(np.load(R/(k+'_semantic.npz'))) for k in MODELS]
    joint=np.logical_and.reduce([t['valid'] for t in a])
    pairs=np.logical_and.reduce([t['four'][...,0].all(1).all(-1) for t in a])
    v['sharedCases']=dict(count=int(joint.sum()),bothObjects=int(joint.all(1).sum()),strictFour=int(pairs.sum()),
                          rowIds=(C+np.where(joint.ravel())[0]*2).tolist())
    write(R/'additional.json',v)
