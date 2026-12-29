"""Predeclared transfer of a sign pattern discovered on Qwen. Not input-only forecasting."""
from p4704_panel import *
from p4704_predict import sumg,ci
from p4704_score import sq
def measure(tag):
    root=R/tag[0]
    if tag!='qwen':assert (R/'pair_lock.json').stat().st_mtime_ns<(root/'arms.npz').stat().st_mtime_ns
    z={k:center(v) for k,v in np.load(root/'arms.npz').items()}
    def f(i):return z[('F'if i%4==0 else 'X')+f'{i:03b}']
    d=np.array([f(i+4)-f(i)for i in range(4)])
    sign=np.array([1,-1,-1,1])
    c=np.mean(sign[:,None,None]*d,axis=0)
    e=ci(4*sumg(sq(c))/sumg(sq(d).sum(0)))
    u=z['target']-z['F000']
    projection=(d*u).sum(-1)
    allsg=np.all(projection*sign[:,None]>0,0)
    inf=read(R/f'{tag}_stats.json')['all']['projections']
    ok=all(inf[k][1]>0 if s>0 else inf[k][2]<0 for k,s in zip(['orig','V','K','KV'],sign))
    match=read(R/f'{tag}_diag.json')['qualified']['rows']
    def score(pred):return 1-sumg(sq(pred-d[3]))/sumg(sq(d[3]))
    pred=(d[0]-d[1]-d[2])/3
    a=score(pred);b=score(d[0]);base=score(d[1]+d[2]-d[0])
    val=dict(E=e,signs=bool(ok),passed=bool(ok and e[0]>=.8 and e[1]>.5),
        rows=int(allsg.sum()),qualified=[int(allsg[match].sum()),len(match)],
        R=ci(a),copy=ci(b),add=ci(base),vsCopy=ci(a-b),vsAdd=ci(a-base),
        useful=bool(a[0]>0 and ci(a-b)[1]>0 and ci(a-base)[1]>0))
    print(tag,val)
    write(R/f'{tag}_pair.json',val)
    np.savez(R/f'{tag}_contrast.npz',projection=projection,signok=allsg,forecast=pred,actual=d[3],common=c)
if __name__=='__main__':
    old.verify(R/'pair_lock.json')
    for tag in sys.argv[1:]or MODELS:measure(tag)
