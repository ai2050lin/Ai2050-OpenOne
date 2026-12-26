from p4624_score import *
def main():
    check_write(Z,1<<23)
    x=np.load(done('dose1')/'probe.npz')
    for k,h in read(Z/'dose1/plan.json')['code24'].items():assert sha(Z.parent.parent/k)==h
    r=np.load(Z/'errors.npz')
    gold=np.array([panel()[i]['gold']for i in x['ids']])
    raw=x['causal'].astype(float)
    y=raw[:,:,:,1]-np.take_along_axis(raw,gold[None,:,None,None],axis=-1)[...,0]
    ds=x['dgrad']
    out={}
    for reg,z in [('prefix',vectors(ds[:,:,:,:9])),('query',vectors(ds[:,:,:,9:])),('margin',y[...,None])]:
        u=contrast(z);e=mag(u-u[0]);out[reg]={}
        for name,t0 in [('all',np.ones((32,2),bool)),('equal',r['match']),('correct',r['valid'][:,3])]:
            ratio=e[1][t0].sum()
            n=int(t0.any(1).sum())
            def dist(i,j):
                v=((e[i]-e[j])*t0).sum(1)
                return ci24(v[t0.any(1)]*n/ratio)
            tab=dict(n=n,recovery=[1-float(b[t0].sum()/ratio)for b in e],vsMid=dist(1,3),vsWrong=dist(4,3),vsRandom=dist(5,3),vsOther=dist(6,3),fullOverOther=dist(8,7))
            out[reg][name]=tab
            if name=='all':print(reg,tab)
    write(Z/'dose.json',out)
if __name__=='__main__':main()