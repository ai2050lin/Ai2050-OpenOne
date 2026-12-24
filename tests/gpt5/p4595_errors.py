"""Post hoc orthogonal decomposition. No change to frozen forecasts."""
from p4595_score import *
def split(y):
    a,b,c,d=y[:,:4].transpose(1,0,2)
    return np.array([a+b+c+d,a+b-c-d,a-b+c-d,a-b-c+d])/4
def compute():
    rr,cc,a,b0,k,f,fr,z,p=read()
    dev=validate95('dev1')
    tr=np.load(dev/'trace.npz')
    r0,c0=read95('dev')
    tj=[i for i,v in enumerate(c0) if v['kind']=='color']
    tw=Family(np.array([r0[c0[i]['a']]['family']for i in tj]))
    j=np.flatnonzero((k=='color')&(fr==1));g=Family(f[j])
    tot={}
    for l in (26,32,40):
        y=center(z['y'+str(l)][j,:4])
        avg=tw.C.mean(0)@center(tr['y'+str(l)][tj,:4]).mean(1)
        base=np.broadcast_to(avg,y.shape)
        table={}
        for name,v in [('constant',base)]+[(f'H{i}',p[f'H{i}_{l}'][j,:4])for i in range(5)]:
            e=split(y-v)
            m=np.array([g.avg(mse(x))for x in e])
            need(abs(m.sum()-g.avg(mse(y-v)))<1.e-10,'Walsh energy')
            table[name]=dict(mse=float(m.sum()),error=m.tolist(),fraction=(m/m.sum()).tolist(),
                 gainVsMean=g.compare(mse(y-v),mse(y-base))['gain'])
        tot[str(l)]=table
    jj=j; g0=Family(f[jj])
    pred=p['H4_40'][jj,:4]
    source=split(center(z['y40'][jj,:4]))
    direction=split(pred)
    risk={}
    for term,index in [('m',2),('q',1)]:
        d=source[index];s=direction[index]
        cos=g0.avg((s*d).mean(1))/np.sqrt(g0.avg(mse(d))*g0.avg(mse(s)))
        risk[term]=dict(alignment=float(cos),relativeRMS=float(np.sqrt(g0.avg(mse(s))/g0.avg(mse(d)))))
    print('error',tot['40'],'field',risk)
    save(D/'errors.json',dict(stage=tot,alignment=risk))
if __name__=='__main__':compute()
