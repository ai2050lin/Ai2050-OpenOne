"""Post-hoc counterexample check: do not infer hidden nonlinearities from KL nonadditivity."""
from p4754_score import *
def analyze(k):
    d=R/k
    f=np.load(d/'output.npz')
    z=f['logits'].astype(float);y=z-z.mean(2,keepdims=True)
    norms=np.load(d/'dose.npz')['norm'].astype(float)
    r=norms[1]/norms[0]
    out={}
    for q,ii in [('new',np.arange(2,512,4)),('bridge',np.arange(512,C))]:
        def squared(x):return (x[:,ii]**2).mean(2)
        actual=y[19]-y[0];direction=y[16]-y[0];size=y[17]-y[0]
        naive=direction+size
        scaled=r[:,None]*direction+size
        err=squared(np.array([actual,actual-naive,actual-scaled]))
        adv=ci(grouped(err[1]-err[2]))
        out[q]=dict(medianScale=float(np.median(r[ii])),mse=err.mean(1).tolist(),errorFraction=(err.mean(1)/err[0].mean()).tolist(),
            advantage=adv,topKL=float(f['kl'][19,ii].mean()))
    print(k,out['new']['errorFraction'],out['new']['advantage'],out['bridge']['errorFraction'])
    return out
if __name__=='__main__':write(R/'interaction.json',{k:analyze(k)for k in MODELS})
