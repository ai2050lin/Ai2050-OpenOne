"""Exploratory out-of-family calibration of previously observed within-genus contrasts."""
from p4643_base import *
def scale(tag):
    check_write(W,1<<22)
    p=verified(tag[0]+'map1')
    f=np.load(p/'forecast.npz');z=np.load(p/'design.npz');te=z['test']
    full=read(A/'panel.json');r=[full[i]for i in te];a=np.load(W/(tag+'_items.npz'))
    L=np.bincount(a['ii']);pref=L.cumsum()-1-[o[tag]['k']for o in r]
    i,j=np.array([(k,v)for k in range(0,len(te),2)for v in range(0,k,2)if L[k]==L[v]and r[k]['genus']==r[v]['genus']]).T
    fam=np.array([r[u]['group'] for u in i])
    def result(actual,forecast):
        x=forecast[i]-forecast[j];y=actual[i]-actual[j]
        xy=cluster(fam,(x*y).sum(1));xx=cluster(fam,(x*x).sum(1));yy=cluster(fam,(y*y).sum(1))
        coef=np.maximum(0,(xy.sum()-xy)/(xx.sum()-xx).clip(1.e-20))
        change=2*coef*xy-coef*coef*xx
        return dict(range=np.quantile(coef,[0,.5,1]).tolist(),gain=interval(change,yy),oracle=float(max(0,xy.mean())**2/max(1.e-20,xx.mean()*yy.mean())))
    o={k:dict(initial=result(a['b'],f[k+'_b'][te]),prefix=result(a['d'][pref],f[k+'_d'][np.isin(z['ii'],te)][pref]))for k in ('char','h0','h8','h14','joint')}
    write(W/(tag+'_scale.json'),o);print(o['h14'])
if __name__=='__main__':scale(sys.argv[1])
