"""Held-family diagnostic. Remove genus tendency with a second name of equal BPE length, without refitting."""
from p4643_base import *
from p4642_score import cos
def run(tag):
    check_write(W,1<<24)
    q=verified(tag[0]+'map1');f=np.load(q/'forecast.npz');p=np.load(q/'design.npz')
    rr=read(A/'panel.json');x=np.load(W/(tag+'_items.npz'))
    te=p['test'];r=[rr[i]for i in te];n=len(te);L=np.bincount(x['ii']);frac=np.cumsum(L)-1
    genus=frac-np.array([o[tag]['k']for o in r]);k=np.isin(p['ii'],te)
    pairs=np.array([(i,j) for i in range(0,n,2) for j in range(0,i,2) if r[i]['genus']==r[j]['genus']and L[i]==L[j]])
    i,j=pairs.T;fam=np.array([r[z]['group']for z in i])
    out={}
    for key in ['h0','h8','h14','joint','char','pos']:
        def report(u,v):
            y=u[i]-u[j];pred=v[i]-v[j]
            e=(y**2).sum(1);err=((y-pred)**2).sum(1)
            return dict(rms=float(np.sqrt(cluster(fam,e/5).mean())),gain=interval(cluster(fam,e-err),cluster(fam,e)),direction=ci34(fam,cos(y,pred)))
        out[key]=dict(n=len(i),base=report(x['b'],f[key+'_b'][te]),prefix=report(x['d'][genus],f[key+'_d'][k][genus]))
    write(W/(tag+'_within.json'),out)
    print(out['h14'])
if __name__=='__main__':run(sys.argv[1])
