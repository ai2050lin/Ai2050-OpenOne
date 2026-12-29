"""Exploratory after opening. Oracle substitutions diagnose the failure of plug-in estimates."""
from p4751_score import *
def detail(k):
    d=R/k;doc=read(R/(k+'.json'));rows=doc['test']
    y=np.load(d/'test.npz')
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    v=y['tokens'][:,:,0].reshape(2,19,-1)
    decode={int(t):tok.decode([int(t)],skip_special_tokens=False).strip().casefold() for t in np.unique(v)}
    hit=np.vectorize(lambda i:decode[int(i)])(v)==np.array([vocab[r['gold']]for r in rows])
    target=join(np.load(d/'testA.npy'),np.load(d/'testV.npy'))
    aa=np.load(d/'testA.npy');vv=np.load(d/'testV.npy')
    a=np.load(d/'forecast_a.npz')['slotsAll'];b=np.load(d/'forecast_v.npz')['slotsAll']
    const=np.load(d/'forecast_j.npz')['constant']
    base=mse(target-const).mean()
    def risk(p,q):return float(100*(1-mse(target-join(p,q)).mean()/base))
    good=hit[:,0]
    harm=good&~hit[:,10]
    return dict(first=int(good[0].sum()),damaged=int(harm.sum()),restored=int((harm&hit[:,11]).sum()),
      noChange=int((v[:,0]==v[:,11]).sum()),trueAlpha=risk(aa,b),trueV=risk(a,vv),bothPred=risk(a,b),
      newCorrect=int((~good&hit[:,10]).sum()))
if __name__=='__main__':
    js={k:detail(k)for k in MODELS};write(R/'diagnose.json',js);print(js)
