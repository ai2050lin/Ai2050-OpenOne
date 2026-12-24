"""Descriptive paired coefficient diagnostics. Gain fitted on test is an oracle only."""
from p4597_predict import *
def coeff():
    guard97();valid97('grad1')
    rr,c=panel96('test');c=c[:330]
    g=Family(np.array([rr[r['a']]['family']for r in c]))
    length=np.array([r['end']-5 for r in rr])
    off=np.r_[0,length.cumsum()]
    a,h=[np.concatenate([np.arange(off[r[k]],off[r[k]+1]) for r in c])for k in 'ab']
    ix=np.r_[0,[length[r['a']] for r in c]].cumsum()
    U=np.load(D/'grad1/local/basis.npz')['active'][:,:64]
    def co(x):return ((x[a]-x[h])@U).astype(float)
    def dot(x,y):return np.add.reduceat((x*y).mean(1),ix[:-1])/np.diff(ix)
    v=co(raw(D96/'test1/local',20)[pos(rr)[1]<11])
    result={}
    for name in ['joint20','local20','direct20']:
        for path,value in jsonread(D/'seal.json')['inputs'].items():
            if path.endswith(name+'.npy'):check(ROOT/path,value)
        p=co(np.load(D/(name+'.npy')))
        A,B,C=[g.C@vec for vec in (dot(v,v),dot(p,p),dot(v,p))]
        def metrics(a,b,c):
            return dict(norm=(b/a)**.5,cos=c/(a*b)**.5,oracleScale=c/b,oracleGain=c*c/(a*b),gain=(2*c-b)/a)
        m=metrics(A.mean(),B.mean(),C.mean());boot=metrics(g.T@A,g.T@B,g.T@C)
        result[name]={k:[float(m[k]),*np.quantile(boot[k],[.025,.975]).tolist()]for k in m}
        print(name,result[name]['norm'],result[name]['cos'],result[name]['oracleGain'],result[name]['gain'])
    save(D/'coeff.json',result)
if __name__=='__main__':coeff()
