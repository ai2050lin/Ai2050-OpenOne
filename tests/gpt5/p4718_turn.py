"""Secondary descriptive rotation decomposition, no prediction fitting."""
from p4718_score import *
def turn(tag):
    f=verify(tag);a=dict(np.load(f/'test.npz'));data={}
    for k in ['K','V','Q','QK','QKV','nativeQK','nativeV']:
        d=response(a[k])-response(a['common'])[:,:,:,None]
        pairs=[]
        for l,r in [(0,1),(1,2),(0,2)]:
            x,y=d[l],d[r]
            rot=2*norm(x)*norm(y)*(1-cos(x,y))
            den=sq(y-x)
            assert np.allclose(avg(rot)*N*8+sq(norm(x)-norm(y)),den)
            signed=(x*y).sum(-1,keepdims=True)/np.maximum(1.e-18,(x*x).sum(-1,keepdims=True))
            pairs.append(dict(turned=ci(avg(rot)*N*8/den),unfit=ci(sq(y-signed*x)/sq(y)),cos=ci(avg(cos(x,y))),change=ci(den/sq(x)),reversal=ci(avg(cos(x,y)<0))))
        x=avg(cos(d[1],d[2])-cos(d[0],d[1]))
        data[k]=dict(pairs=pairs,adv=ci(x))
    write(R/f'{tag}_turn.json',data)
    print(tag,'turn',*[round(p['turned'][0],3)for p in data['QKV']['pairs']],'alignment diff',data['QKV']['adv'])
if __name__=='__main__':
    check_write(R,1<<24)
    for tag in sys.argv[1:] or MODELS:turn(tag)
